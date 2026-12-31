#[cfg(feature = "metal")]
use crate::metal_kernels;
#[cfg(all(feature = "cuda", feature = "cutlass"))]
use crate::workspace::{get_moe_activation_pool, get_moe_cutlass_workspace};
#[cfg(feature = "cuda")]
use candle_core::cuda_backend::cudarc::driver::DevicePtr;
use candle_core::quantized::QTensor;
use candle_core::{Result, Tensor};
#[cfg(feature = "cuda")]
use kernels::ffi;

/// Fuse the FP32 gate, multiply and conversion only when the next
/// projection consumes BF16. Indexed GEMV still quantizes from FP32.
#[cfg(feature = "cuda")]
pub fn gguf_prefill_swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    use candle_core::{DType, Storage};
    let count = gate.elem_count();
    if gate.shape() != up.shape()
        || !gate.device().same_device(up.device())
        || !(1..=i32::MAX as usize).contains(&count)
        || !gate.is_contiguous()
        || !up.is_contiguous()
    {
        candle_core::bail!("invalid GGUF prefill gate/up layout");
    }
    let ptr = |t: &Tensor| -> Result<*const f32> {
        let (storage, layout) = t.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            candle_core::bail!("expected CUDA gate/up storage")
        };
        Ok(*c
            .as_cuda_slice::<f32>()?
            .slice(layout.start_offset()..)
            .device_ptr() as _)
    };
    let dev = gate.device().as_cuda_device()?;
    let out = unsafe { Tensor::empty_(gate.shape(), DType::BF16, gate.device()) }?;
    {
        let (storage, _) = out.storage_and_layout();
        let Storage::Cuda(c) = &*storage else {
            unreachable!()
        };
        let rc = unsafe {
            ffi::gguf_prefill_swiglu_bf16(
                ptr(gate)?,
                ptr(up)?,
                *c.as_cuda_slice::<half::bf16>()?.device_ptr() as _,
                count as i32,
                *dev.cu_stream() as i64,
            )
        };
        if rc != 0 {
            candle_core::bail!("GGUF SwiGLU failed: {rc}");
        }
    }
    Ok(out)
}

/// Sum already weighted expert rows [tokens, topk, hidden] in routing order.
pub fn sum_experts(rows: &Tensor) -> Result<Tensor> {
    sum_experts_impl(rows, rows.dtype())
}

/// Reduce in FP32, rounding just the final result for a single rank.
#[cfg(feature = "cuda")]
pub fn sum_experts_bf16(rows: &Tensor) -> Result<Tensor> {
    sum_experts_impl(rows, candle_core::DType::BF16)
}

/// Preserve FP32 through the route reduction and subsequent collective.
pub fn sum_experts_f32(rows: &Tensor) -> Result<Tensor> {
    sum_experts_impl(rows, candle_core::DType::F32)
}

fn sum_experts_impl(rows: &Tensor, dtype: candle_core::DType) -> Result<Tensor> {
    #[cfg(feature = "cuda")]
    {
        use candle_core::{DType, Storage};
        let (tokens, topk, width) = rows.dims3()?;
        let count = tokens.saturating_mul(width);
        if rows.device().is_cuda()
            && rows.is_contiguous()
            && (1..=32).contains(&topk)
            && (1..=i32::MAX as usize).contains(&count)
            && matches!(rows.dtype(), DType::F32 | DType::BF16)
        {
            let ptr = |t: &Tensor| -> Result<*const core::ffi::c_void> {
                let (storage, layout) = t.storage_and_layout();
                let Storage::Cuda(c) = &*storage else {
                    candle_core::bail!("expected CUDA storage")
                };
                let offset = layout.start_offset();
                Ok(match t.dtype() {
                    DType::F32 => *c.as_cuda_slice::<f32>()?.slice(offset..).device_ptr(),
                    DType::BF16 => *c
                        .as_cuda_slice::<half::bf16>()?
                        .slice(offset..)
                        .device_ptr(),
                    _ => unreachable!(),
                } as *const core::ffi::c_void)
            };
            // Every channel is written once, with FP32 accumulation for both types.
            let out = unsafe { Tensor::empty_((tokens, width), dtype, rows.device()) }?;
            let rc = unsafe {
                ffi::moe_sum_experts(
                    ptr(rows)?,
                    ptr(&out)?.cast_mut(),
                    width as i32,
                    count as i32,
                    topk as i32,
                    (rows.dtype() == DType::BF16) as i32,
                    (dtype == DType::F32) as i32,
                    *rows.device().as_cuda_device()?.cu_stream() as i64,
                )
            };
            if rc != 0 {
                candle_core::bail!("CUDA expert reduction failed: {rc}");
            }
            return Ok(out);
        }
    }
    if rows.dtype() == candle_core::DType::F32 && dtype == candle_core::DType::BF16 {
        return rows.sum(candle_core::D::Minus2)?.to_dtype(dtype);
    }
    rows.to_dtype(dtype)?.sum(candle_core::D::Minus2)
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn expert_sum_matches_strided_reduction() -> Result<()> {
    use candle_core::{DType, Device};
    let dev = Device::new_cuda(0)?;
    for dtype in [DType::BF16, DType::F32] {
        if dtype == DType::BF16
            && crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80
        {
            continue;
        }
        for (tokens, topk, width) in [(1, 8, 2048), (17, 8, 131), (3, 6, 128)] {
            let rows = Tensor::rand(-1f32, 1., (tokens + 1, topk, width), &dev)?
                .to_dtype(dtype)?
                .narrow(0, 1, tokens)?;
            let fp32 = sum_experts_f32(&rows)?;
            let bf16 = sum_experts_bf16(&rows)?;
            assert_eq!(
                bf16.to_dtype(DType::F32)?.to_vec2::<f32>()?,
                fp32.to_dtype(DType::BF16)?
                    .to_dtype(DType::F32)?
                    .to_vec2::<f32>()?
            );
            assert_eq!(
                fp32.to_vec2::<f32>()?,
                rows.to_dtype(DType::F32)?.sum(1)?.to_vec2::<f32>()?
            );
            let diff = (sum_experts(&rows)? - rows.sum(1)?)?;
            assert_eq!(
                diff.to_dtype(DType::F32)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?,
                0.
            );
        }
    }
    Ok(())
}

#[cfg(any(all(feature = "cuda", feature = "cutlass"), test))]
fn pad_to(val: usize, align: usize) -> usize {
    (val + align - 1) / align * align
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
struct RoutedRowsMetadata {
    sorted_token_ids: Vec<u32>,
    scatter_ids: Vec<u32>,
    expert_offsets: Vec<u32>,
    expert_counts: Vec<u32>,
    sf_offsets: Vec<u32>,
    problem_sizes: Vec<u32>,
    total_sf_rows: usize,
    total_expanded: usize,
}

#[cfg(test)]
fn build_routed_rows_metadata(
    indices_cpu: &[Vec<u32>],
    num_experts: usize,
    n: usize,
    k: usize,
    input_has_topk_dim: bool,
) -> Result<RoutedRowsMetadata> {
    let num_tokens = indices_cpu.len();
    let topk = indices_cpu.first().map_or(0, Vec::len);
    for (token_idx, row) in indices_cpu.iter().enumerate() {
        if row.len() != topk {
            candle_core::bail!(
                "moe_gemm_nvfp4: inconsistent topk width at token {}: expected {}, got {}",
                token_idx,
                topk,
                row.len()
            );
        }
    }

    let total_expanded = num_tokens * topk;
    let mut expanded: Vec<(u32, usize, u32)> = Vec::with_capacity(total_expanded);
    for (token_idx, row) in indices_cpu.iter().enumerate() {
        for (slot_idx, &expert_id) in row.iter().enumerate() {
            if expert_id as usize >= num_experts {
                candle_core::bail!(
                    "moe_gemm_nvfp4: expert index {} out of range for {} experts",
                    expert_id,
                    num_experts
                );
            }
            let expanded_row = token_idx * topk + slot_idx;
            let source_row = if input_has_topk_dim {
                expanded_row as u32
            } else {
                token_idx as u32
            };
            expanded.push((expert_id, expanded_row, source_row));
        }
    }

    expanded.sort_by(|lhs, rhs| lhs.0.cmp(&rhs.0).then(lhs.1.cmp(&rhs.1)));

    let sorted_token_ids: Vec<u32> = expanded.iter().map(|&(_, _, src)| src).collect();
    let scatter_ids: Vec<u32> = expanded.iter().map(|&(_, orig, _)| orig as u32).collect();

    let mut expert_offsets = vec![0u32; num_experts];
    let mut expert_counts = vec![0u32; num_experts];
    for &(expert_id, _, _) in &expanded {
        expert_counts[expert_id as usize] += 1;
    }
    let mut offset = 0u32;
    for expert_idx in 0..num_experts {
        expert_offsets[expert_idx] = offset;
        offset += expert_counts[expert_idx];
    }

    let mut problem_sizes = vec![0u32; num_experts * 3];
    let mut sf_offsets = vec![0u32; num_experts];
    let mut total_sf_rows = 0usize;
    for expert_idx in 0..num_experts {
        problem_sizes[expert_idx * 3] = expert_counts[expert_idx];
        problem_sizes[expert_idx * 3 + 1] = n as u32;
        problem_sizes[expert_idx * 3 + 2] = k as u32;
        sf_offsets[expert_idx] = total_sf_rows as u32;
        total_sf_rows += pad_to(expert_counts[expert_idx] as usize, 128);
    }

    Ok(RoutedRowsMetadata {
        sorted_token_ids,
        scatter_ids,
        expert_offsets,
        expert_counts,
        sf_offsets,
        problem_sizes,
        total_sf_rows,
        total_expanded,
    })
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
fn cuda_dtype_code(dtype: candle_core::DType) -> Result<i32> {
    match dtype {
        candle_core::DType::F16 => Ok(0),
        candle_core::DType::BF16 => Ok(1),
        _ => candle_core::bail!("only f16/bf16 are supported for flashinfer fused moe"),
    }
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
fn cuda_ptr_f16bf16(t: &Tensor) -> Result<*const core::ffi::c_void> {
    use candle_core as candle;
    let (storage, _) = t.storage_and_layout();
    match (&*storage, t.dtype()) {
        (candle::Storage::Cuda(c), candle_core::DType::F16) => {
            Ok(*c.as_cuda_slice::<half::f16>()?.device_ptr() as *const core::ffi::c_void)
        }
        (candle::Storage::Cuda(c), candle_core::DType::BF16) => {
            Ok(*c.as_cuda_slice::<half::bf16>()?.device_ptr() as *const core::ffi::c_void)
        }
        _ => candle_core::bail!("expected CUDA f16/bf16 tensor"),
    }
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
fn cuda_ptr_u8(t: &Tensor) -> Result<*const u8> {
    use candle_core as candle;
    let (storage, _) = t.storage_and_layout();
    match (&*storage, t.dtype()) {
        (candle::Storage::Cuda(c), candle_core::DType::U8) => {
            Ok(*c.as_cuda_slice::<u8>()?.device_ptr() as *const u8)
        }
        _ => candle_core::bail!("expected CUDA u8 tensor"),
    }
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
fn cuda_ptr_f32(t: &Tensor) -> Result<*const f32> {
    use candle_core as candle;
    let (storage, _) = t.storage_and_layout();
    match (&*storage, t.dtype()) {
        (candle::Storage::Cuda(c), candle_core::DType::F32) => {
            Ok(*c.as_cuda_slice::<f32>()?.device_ptr() as *const f32)
        }
        _ => candle_core::bail!("expected CUDA f32 tensor"),
    }
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
fn cuda_ptr_topk_ids_i32(t: &Tensor) -> Result<*const i32> {
    use candle_core as candle;
    let (storage, _) = t.storage_and_layout();
    match (&*storage, t.dtype()) {
        (candle::Storage::Cuda(c), candle_core::DType::U32) => {
            Ok(*c.as_cuda_slice::<u32>()?.device_ptr() as *const i32)
        }
        _ => candle_core::bail!("expected CUDA u32 tensor for topk ids"),
    }
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
fn cuda_mut_ptr_f16bf16(t: &Tensor) -> Result<*mut core::ffi::c_void> {
    use candle_core as candle;
    let (storage, _) = t.storage_and_layout();
    match (&*storage, t.dtype()) {
        (candle::Storage::Cuda(c), candle_core::DType::F16) => {
            Ok(*c.as_cuda_slice::<half::f16>()?.device_ptr() as *mut core::ffi::c_void)
        }
        (candle::Storage::Cuda(c), candle_core::DType::BF16) => {
            Ok(*c.as_cuda_slice::<half::bf16>()?.device_ptr() as *mut core::ffi::c_void)
        }
        _ => candle_core::bail!("expected CUDA f16/bf16 tensor"),
    }
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
pub fn flashinfer_fused_moe(
    input: &Tensor,
    topk_ids: &Tensor,
    topk_weights: &Tensor,
    gate_up_weights: &Tensor,
    down_weights: &Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "trtllm")]
    crate::trtllm_cubin_loader::init_cubin_loader();

    let (num_tokens, hidden_size) = input.dims2()?;
    let (num_experts, gate_up_n, gate_up_k) = gate_up_weights.dims3()?;
    let (down_experts, down_n, down_k) = down_weights.dims3()?;
    let (topk_tokens, top_k) = topk_ids.dims2()?;
    let (topk_w_tokens, topk_w_k) = topk_weights.dims2()?;
    if !input.is_contiguous()
        || !topk_ids.is_contiguous()
        || !topk_weights.is_contiguous()
        || !gate_up_weights.is_contiguous()
        || !down_weights.is_contiguous()
    {
        candle_core::bail!("flashinfer fused moe expects contiguous tensors");
    }
    if topk_tokens != num_tokens || topk_w_tokens != num_tokens || topk_w_k != top_k {
        candle_core::bail!("flashinfer fused moe: invalid topk tensors");
    }
    if gate_up_k != hidden_size || down_experts != num_experts || down_n != hidden_size {
        candle_core::bail!("flashinfer fused moe: invalid tensor shapes for moe weights");
    }
    if gate_up_n % 2 != 0 {
        candle_core::bail!("flashinfer fused moe: gate_up second dim must be even");
    }
    if down_k * 2 != gate_up_n {
        candle_core::bail!("flashinfer fused moe: gate_up/down intermediate dims mismatch");
    }
    let input_dtype = cuda_dtype_code(input.dtype())?;
    let weight_dtype = cuda_dtype_code(gate_up_weights.dtype())?;
    if input_dtype != weight_dtype {
        candle_core::bail!("flashinfer fused moe: input and weight dtype must match");
    }
    let dev = input.device().as_cuda_device()?;
    let stream = *dev.cu_stream() as i64;

    let output = Tensor::zeros((num_tokens, hidden_size), input.dtype(), input.device())?;
    let status = unsafe {
        ffi::flashinfer_fused_moe_bf16(
            cuda_ptr_f16bf16(input)?,
            cuda_ptr_topk_ids_i32(topk_ids)?,
            cuda_ptr_f32(topk_weights)?,
            cuda_ptr_f16bf16(gate_up_weights)?,
            cuda_ptr_f16bf16(down_weights)?,
            cuda_mut_ptr_f16bf16(&output)?,
            num_tokens as i32,
            hidden_size as i32,
            down_k as i32,
            num_experts as i32,
            top_k as i32,
            input_dtype,
            weight_dtype,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("flashinfer fused moe bf16 kernel failed with status {status}");
    }
    Ok(output)
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
pub fn flashinfer_fused_moe_fp8(
    input: &Tensor,
    topk_ids: &Tensor,
    topk_weights: &Tensor,
    gate_up_weights: &Tensor,
    gate_up_scales: &Tensor,
    down_weights: &Tensor,
    down_scales: &Tensor,
) -> Result<Tensor> {
    #[cfg(feature = "trtllm")]
    crate::trtllm_cubin_loader::init_cubin_loader();

    let (num_tokens, hidden_size) = input.dims2()?;
    let (num_experts, gate_up_n, gate_up_k) = gate_up_weights.dims3()?;
    let (down_experts, down_n, down_k) = down_weights.dims3()?;
    let (gate_up_scale_experts, gate_up_scale_n, gate_up_scale_k) = gate_up_scales.dims3()?;
    let (down_scale_experts, down_scale_n, down_scale_k) = down_scales.dims3()?;
    let (topk_tokens, top_k) = topk_ids.dims2()?;
    let (topk_w_tokens, topk_w_k) = topk_weights.dims2()?;
    if !input.is_contiguous()
        || !topk_ids.is_contiguous()
        || !topk_weights.is_contiguous()
        || !gate_up_weights.is_contiguous()
        || !gate_up_scales.is_contiguous()
        || !down_weights.is_contiguous()
        || !down_scales.is_contiguous()
    {
        candle_core::bail!("flashinfer fused moe fp8 expects contiguous tensors");
    }
    if gate_up_weights.dtype() != candle_core::DType::U8
        || down_weights.dtype() != candle_core::DType::U8
        || gate_up_scales.dtype() != candle_core::DType::F32
        || down_scales.dtype() != candle_core::DType::F32
    {
        candle_core::bail!("flashinfer fused moe fp8 expects u8 weights and f32 scales");
    }
    if topk_tokens != num_tokens || topk_w_tokens != num_tokens || topk_w_k != top_k {
        candle_core::bail!("flashinfer fused moe fp8: invalid topk tensors");
    }
    if gate_up_k != hidden_size || down_experts != num_experts || down_n != hidden_size {
        candle_core::bail!("flashinfer fused moe fp8: invalid tensor shapes for moe weights");
    }
    if gate_up_n % 2 != 0 || down_k * 2 != gate_up_n {
        candle_core::bail!("flashinfer fused moe fp8: gate_up/down intermediate dims mismatch");
    }
    if gate_up_scale_experts != num_experts || down_scale_experts != num_experts {
        candle_core::bail!("flashinfer fused moe fp8: scale tensor expert dim mismatch");
    }
    if hidden_size % 128 != 0 || down_k % 128 != 0 {
        candle_core::bail!(
            "flashinfer fused moe fp8: hidden/intermediate dims must be divisible by 128"
        );
    }
    let expected_gate_up_scale_n = gate_up_n / 128;
    let expected_gate_up_scale_k = hidden_size / 128;
    let expected_down_scale_n = hidden_size / 128;
    let expected_down_scale_k = down_k / 128;
    if gate_up_scale_n != expected_gate_up_scale_n
        || gate_up_scale_k != expected_gate_up_scale_k
        || down_scale_n != expected_down_scale_n
        || down_scale_k != expected_down_scale_k
    {
        candle_core::bail!(
            "flashinfer fused moe fp8: invalid scale tensor shapes, expected gate_up=[{num_experts}, {expected_gate_up_scale_n}, {expected_gate_up_scale_k}], down=[{num_experts}, {expected_down_scale_n}, {expected_down_scale_k}]"
        );
    }
    let input_dtype = cuda_dtype_code(input.dtype())?;
    let dev = input.device().as_cuda_device()?;
    let stream = *dev.cu_stream() as i64;

    let output = Tensor::zeros(
        (num_tokens, hidden_size),
        candle_core::DType::BF16,
        input.device(),
    )?;
    let status = unsafe {
        ffi::flashinfer_fused_moe_fp8(
            cuda_ptr_f16bf16(input)?,
            cuda_ptr_topk_ids_i32(topk_ids)?,
            cuda_ptr_f32(topk_weights)?,
            cuda_ptr_u8(gate_up_weights)?,
            cuda_ptr_f32(gate_up_scales)?,
            cuda_ptr_u8(down_weights)?,
            cuda_ptr_f32(down_scales)?,
            cuda_mut_ptr_f16bf16(&output)?,
            num_tokens as i32,
            hidden_size as i32,
            down_k as i32,
            num_experts as i32,
            top_k as i32,
            input_dtype,
            stream,
        )
    };
    if status != 0 {
        candle_core::bail!("flashinfer fused moe fp8 kernel failed with status {status}");
    }
    Ok(output)
}

#[cfg(all(feature = "cuda", feature = "flashinfer"))]
pub fn flashinfer_mxfp4_fused_moe(
    input: &Tensor,
    topk_ids: &Tensor,
    topk_weights: &Tensor,
    gate_up_weights: &Tensor,
    gate_up_scales: &Tensor,
    down_weights: &Tensor,
    down_scales: &Tensor,
    num_tokens: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
) -> Result<Tensor> {
    use candle_core::Storage;

    #[cfg(feature = "trtllm")]
    crate::trtllm_cubin_loader::init_cubin_loader();

    let dev = input.device();
    let dtype = input.dtype();

    let sm_version = crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) as usize;
    if sm_version < 100 {
        candle_core::bail!("flashinfer_mxfp4_fused_moe requires Blackwell (sm100+)");
    }

    let cuda_dev = dev.as_cuda_device()?;
    let stream = *cuda_dev.cu_stream() as i64;

    let input_dtype_code: i32 = match dtype {
        candle_core::DType::F16 => 0,
        candle_core::DType::BF16 => 1,
        _ => candle_core::bail!(
            "flashinfer_mxfp4_fused_moe: unsupported input dtype {:?}",
            dtype
        ),
    };

    let output = Tensor::zeros((num_tokens, hidden_size), dtype, dev)?;

    fn cuda_ptr(s: &Storage, dtype: candle_core::DType) -> candle_core::Result<u64> {
        match s {
            Storage::Cuda(c) => match dtype {
                candle_core::DType::F16 => Ok(*c.as_cuda_slice::<half::f16>()?.device_ptr()),
                candle_core::DType::BF16 => Ok(*c.as_cuda_slice::<half::bf16>()?.device_ptr()),
                candle_core::DType::U8
                | candle_core::DType::F8E8M0
                | candle_core::DType::F8E4M3 => Ok(*c.as_cuda_slice::<u8>()?.device_ptr()),
                candle_core::DType::U32 => Ok(*c.as_cuda_slice::<u32>()?.device_ptr()),
                candle_core::DType::F32 => Ok(*c.as_cuda_slice::<f32>()?.device_ptr()),
                _ => candle_core::bail!("unsupported dtype {:?}", dtype),
            },
            _ => candle_core::bail!("tensor must be on CUDA"),
        }
    }

    {
        let (input_s, _) = input.storage_and_layout();
        let (topk_ids_s, _) = topk_ids.storage_and_layout();
        let (topk_weights_s, _) = topk_weights.storage_and_layout();
        let (gate_up_w_s, _) = gate_up_weights.storage_and_layout();
        let (gate_up_s_s, _) = gate_up_scales.storage_and_layout();
        let (down_w_s, _) = down_weights.storage_and_layout();
        let (down_s_s, _) = down_scales.storage_and_layout();
        let (output_s, _) = output.storage_and_layout();

        let status = unsafe {
            ffi::flashinfer_fused_moe_mxfp4(
                cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void,
                cuda_ptr(&topk_ids_s, candle_core::DType::U32)? as *const i32,
                cuda_ptr(&topk_weights_s, candle_core::DType::F32)? as *const f32,
                cuda_ptr(&gate_up_w_s, candle_core::DType::U8)? as *const u8,
                cuda_ptr(&gate_up_s_s, candle_core::DType::U8)? as *const u8,
                cuda_ptr(&down_w_s, candle_core::DType::U8)? as *const u8,
                cuda_ptr(&down_s_s, candle_core::DType::U8)? as *const u8,
                cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void,
                num_tokens as i32,
                hidden_size as i32,
                intermediate_size as i32,
                num_experts as i32,
                top_k as i32,
                input_dtype_code,
                stream,
            )
        };

        if status != 0 {
            candle_core::bail!("flashinfer_fused_moe_mxfp4 returned error code {}", status);
        }
    }

    Ok(output)
}

#[cfg(feature = "cuda")]
pub fn moe_gemm(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core as candle;
    use candle_core::cuda_backend::WrapErr;
    use candle_core::DType;
    use half::{bf16, f16};

    fn cuda_fwd<
        T: candle::cuda_backend::CudaDType + candle::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        input: &Tensor,
        weights: &Tensor,
        topk_weights: &Option<Tensor>,
        sorted_token_ids: &Tensor,
        experts_ids: &Tensor,
        topk: usize,
        is_prefill: bool,
    ) -> Result<Tensor> {
        let (input_rows, size_k1) = input.dims2()?;
        let size_m = if topk_weights.is_none() {
            input_rows * topk
        } else {
            input_rows
        };
        let (num_experts, size_n, size_k) = weights.dims3()?;
        assert!(
            size_k == size_k1,
            "input {:?} and weight {:?} last dim mismatch!",
            size_k1,
            size_k
        );
        let dev = input.device().as_cuda_device()?;
        let data_type = match input.dtype() {
            DType::F16 => 0,
            DType::BF16 => 1,
            _ => {
                candle_core::bail!("moe_gemm_wmma only accept f16/bf16 inputs!")
            }
        };

        let (input, _) = input.storage_and_layout();
        let input = match &*input {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => candle::bail!("input must be a cuda tensor"),
        };

        let (weights, _) = weights.storage_and_layout();
        let weights = match &*weights {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => candle::bail!("weight must be a cuda tensor"),
        };

        let (sorted_token_ids, _) = sorted_token_ids.storage_and_layout();
        let sorted_token_ids = match &*sorted_token_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("sorted_token_ids must be a cuda tensor"),
        };

        let (experts_ids, _) = experts_ids.storage_and_layout();
        let experts_ids = match &*experts_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("experts_ids must be a cuda tensor"),
        };

        let topk_weights_ptr = if let Some(topk_weights) = &topk_weights {
            let (topk_weights, _) = topk_weights.storage_and_layout();
            let topk_weights = match &*topk_weights {
                candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => candle::bail!("topk_weights must be a cuda tensor"),
            };
            *topk_weights.device_ptr() as *const f32
        } else {
            std::ptr::null() as *const f32
        };

        let output = unsafe { dev.alloc::<T>(size_m * size_n) }.w()?;

        let stream = *dev.cu_stream() as i64;
        use core::ffi::c_void;

        unsafe {
            if is_prefill || size_m > 128 {
                let expert_counts = dev.alloc::<u32>(num_experts).w()?;
                let expert_offsets = dev.alloc::<u32>(num_experts + 1).w()?;
                ffi::moe_gemm_wmma(
                    *input.device_ptr() as *const c_void,   // [size_m, size_k]
                    *weights.device_ptr() as *const c_void, // [num_experts, size_n, size_k]
                    *sorted_token_ids.device_ptr() as *const i32,
                    *experts_ids.device_ptr() as *const i32,
                    topk_weights_ptr,
                    *output.device_ptr() as *mut c_void, // [size_m, size_n]
                    *expert_counts.device_ptr() as *mut i32, // pre-allocated buffer [num_experts]
                    *expert_offsets.device_ptr() as *mut i32, // pre-allocated buffer [num_experts + 1]
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    data_type as i32, // 0=float16, 1=bf16 (for input/output)
                    is_prefill,
                    stream as i64,
                );
            } else {
                ffi::moe_gemv(
                    *input.device_ptr() as *const c_void,   // [size_m, size_k]
                    *weights.device_ptr() as *const c_void, // [num_experts, size_n, size_k]
                    *sorted_token_ids.device_ptr() as *const i32,
                    *experts_ids.device_ptr() as *const i32,
                    topk_weights_ptr,
                    *output.device_ptr() as *mut c_void, // [size_m, size_n]
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    data_type as i32, // 0=float16, 1=bf16 (for input/output)
                    stream as i64,
                );
            }
        }

        let output = candle::CudaStorage::wrap_cuda_slice(output, dev.clone());
        let output = Tensor::from_storage(candle::Storage::Cuda(output), (size_m, size_n))?;

        Ok(output)
    }

    match input.dtype() {
        DType::F16 => cuda_fwd::<f16>(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
        ),
        DType::BF16 => cuda_fwd::<bf16>(
            input,
            weights,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            is_prefill,
        ),
        _ => {
            candle_core::bail!("moe_gemm only accept f16/bf16 inputs!")
        }
    }
}

/// Grouped MoE GEMM for compressed-tensors WNA16 weights.
///
/// `weights` has shape `[experts, N, K / (32 / bits)]` and contains the
/// dense little-endian INT4/INT8 packing emitted by compressed-tensors.
/// `weight_scales` has shape `[experts, N, K / group_size]` and is symmetric.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_wna16(
    input: &Tensor,
    weights: &Tensor,
    weight_scales: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    bits: usize,
    group_size: usize,
    is_prefill: bool,
    legacy_gptq: bool,
) -> Result<Tensor> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle::cuda_backend::WrapErr;
    use candle_core as candle;
    use half::{bf16, f16};
    use std::ffi::c_void;

    fn cuda_fwd<
        T: candle::cuda_backend::CudaDType + candle::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        input: &Tensor,
        weights: &Tensor,
        weight_scales: &Tensor,
        topk_weights: &Option<Tensor>,
        sorted_token_ids: &Tensor,
        experts_ids: &Tensor,
        topk: usize,
        bits: usize,
        group_size: usize,
        is_prefill: bool,
        legacy_gptq: bool,
    ) -> Result<Tensor> {
        let (input_rows, size_k) = input.dims2()?;
        let (num_experts, size_n, packed_k) = weights.dims3()?;
        // Gate/up receives one row per token and expands to one row per
        // routed assignment. Down receives those expanded rows already.
        let size_m = if topk_weights.is_none() {
            input_rows * topk
        } else {
            input_rows
        };
        let expected_packed_k = (size_k + (32 / bits) - 1) / (32 / bits);
        if bits == 0 || bits > 8 || 32 % bits != 0 || packed_k != expected_packed_k {
            candle_core::bail!("invalid compressed-tensors WNA16 packed shape or bit width");
        }
        if group_size == 0 || size_k % group_size != 0 {
            candle_core::bail!("compressed-tensors WNA16 requires K divisible by group_size");
        }
        let (scale_experts, scale_n, scale_k) = weight_scales.dims3()?;
        if (scale_experts, scale_n, scale_k) != (num_experts, size_n, size_k / group_size) {
            candle_core::bail!(
                "invalid WNA16 scale shape: expected [{num_experts}, {size_n}, {}], got {:?}",
                size_k / group_size,
                weight_scales.dims()
            );
        }
        // Keep scales in F32 regardless of activation dtype. Loading them as
        // F16/BF16 throws away mantissa when the checkpoint (or an F32 source)
        // had more precision; dequant already multiplies in float.
        if weight_scales.dtype() != candle::DType::F32 {
            candle_core::bail!(
                "WNA16 weight_scales must be F32 (got {:?}); load with DType::F32",
                weight_scales.dtype()
            );
        }

        let dtype = match input.dtype() {
            candle::DType::F16 => 0,
            candle::DType::BF16 => 1,
            dtype => candle::bail!("WNA16 MoE only supports F16/BF16 input, got {dtype:?}"),
        };
        let zero_point = if legacy_gptq {
            (1usize << (bits - 1)) - 1
        } else {
            1usize << (bits - 1)
        };
        let dev = input.device().as_cuda_device()?;
        let (input_s, input_l) = input.storage_and_layout();
        let input_s = match &*input_s {
            candle::Storage::Cuda(s) => s,
            _ => candle::bail!("WNA16 input must be a CUDA tensor"),
        };
        let (weights_s, weights_l) = weights.storage_and_layout();
        let weights_s = match &*weights_s {
            candle::Storage::Cuda(s) => s,
            _ => candle::bail!("WNA16 weights must be a CUDA tensor"),
        };
        let (scales_s, scales_l) = weight_scales.storage_and_layout();
        let scales_s = match &*scales_s {
            candle::Storage::Cuda(s) => s,
            _ => candle::bail!("WNA16 scales must be a CUDA tensor"),
        };
        let input = input_s
            .as_cuda_slice::<T>()?
            .slice(input_l.start_offset()..);
        let weights = weights_s
            .as_cuda_slice::<u32>()?
            .slice(weights_l.start_offset()..);
        let scales = scales_s
            .as_cuda_slice::<f32>()?
            .slice(scales_l.start_offset()..);

        let (sorted_s, sorted_l) = sorted_token_ids.storage_and_layout();
        let sorted_s = match &*sorted_s {
            candle::Storage::Cuda(s) => s,
            _ => candle::bail!("sorted token ids must be a CUDA tensor"),
        };
        let sorted = sorted_s
            .as_cuda_slice::<u32>()?
            .slice(sorted_l.start_offset()..);
        let (experts_s, experts_l) = experts_ids.storage_and_layout();
        let experts_s = match &*experts_s {
            candle::Storage::Cuda(s) => s,
            _ => candle::bail!("expert ids must be a CUDA tensor"),
        };
        let experts = experts_s
            .as_cuda_slice::<u32>()?
            .slice(experts_l.start_offset()..);
        let topk_ptr = if let Some(weights) = topk_weights {
            let (s, l) = weights.storage_and_layout();
            let s = match &*s {
                candle::Storage::Cuda(s) => s,
                _ => candle::bail!("topk weights must be a CUDA tensor"),
            };
            let slice = s.as_cuda_slice::<f32>()?.slice(l.start_offset()..);
            *slice.device_ptr() as *const f32
        } else {
            std::ptr::null()
        };

        let output = unsafe { dev.alloc::<T>(size_m * size_n) }.w()?;
        let stream = *dev.cu_stream() as i64;

        // Decode is a matrix-vector workload.  Avoid the grouped WMMA
        // launcher (and its expert-count/offset scan) when only a small
        // number of routed rows are present.
        if !is_prefill {
            unsafe {
                crate::kernels::ffi::moe_gemv_wna16(
                    *input.device_ptr() as *const c_void,
                    *weights.device_ptr() as *const u32,
                    *scales.device_ptr() as *const f32 as *const c_void,
                    *sorted.device_ptr() as *const i32,
                    *experts.device_ptr() as *const i32,
                    topk_ptr,
                    *output.device_ptr() as *mut c_void,
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    bits as i32,
                    group_size as i32,
                    zero_point as i32,
                    dtype,
                    stream,
                );
            }
            return Ok(Tensor::from_storage(
                candle::Storage::Cuda(candle::CudaStorage::wrap_cuda_slice(output, dev.clone())),
                (size_m, size_n),
            )?);
        }

        let counts = unsafe { dev.alloc::<i32>(num_experts) }.w()?;
        let offsets = unsafe { dev.alloc::<i32>(num_experts + 1) }.w()?;
        unsafe {
            crate::kernels::ffi::moe_gemm_wmma_wna16(
                *input.device_ptr() as *const c_void,
                *weights.device_ptr() as *const u32,
                *scales.device_ptr() as *const f32 as *const c_void,
                *sorted.device_ptr() as *const i32,
                *experts.device_ptr() as *const i32,
                topk_ptr,
                *output.device_ptr() as *mut c_void,
                *counts.device_ptr() as *mut i32,
                *offsets.device_ptr() as *mut i32,
                num_experts as i32,
                topk as i32,
                size_m as i32,
                size_n as i32,
                size_k as i32,
                bits as i32,
                group_size as i32,
                zero_point as i32,
                dtype,
                is_prefill,
                stream,
            );
        }
        Ok(Tensor::from_storage(
            candle::Storage::Cuda(candle::CudaStorage::wrap_cuda_slice(output, dev.clone())),
            (size_m, size_n),
        )?)
    }

    match input.dtype() {
        candle::DType::F16 => cuda_fwd::<f16>(
            input,
            weights,
            weight_scales,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            bits,
            group_size,
            is_prefill,
            legacy_gptq,
        ),
        candle::DType::BF16 => cuda_fwd::<bf16>(
            input,
            weights,
            weight_scales,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            bits,
            group_size,
            is_prefill,
            legacy_gptq,
        ),
        dtype => candle_core::bail!("WNA16 MoE only supports F16/BF16 input, got {dtype:?}"),
    }
}

/// Grouped MoE GEMM for compressed-tensors WNA16 weights (Metal / non-CUDA).
///
/// Same signature and semantics as the CUDA `moe_gemm_wna16` so callers do not
/// need feature-gated call sites.
#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_wna16(
    input: &Tensor,
    weights: &Tensor,
    weight_scales: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    bits: usize,
    group_size: usize,
    is_prefill: bool,
    legacy_gptq: bool,
) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    {
        use candle_core::{DType, Storage};

        let (input_rows, size_k) = input.dims2()?;
        let (num_experts, size_n, packed_k) = weights.dims3()?;
        let size_m = if topk_weights.is_none() {
            input_rows * topk
        } else {
            input_rows
        };
        let expected_packed_k = (size_k + (32 / bits) - 1) / (32 / bits);
        if bits == 0 || bits > 8 || 32 % bits != 0 || packed_k != expected_packed_k {
            candle_core::bail!("invalid compressed-tensors WNA16 packed shape or bit width");
        }
        if group_size == 0 || size_k % group_size != 0 {
            candle_core::bail!("compressed-tensors WNA16 requires K divisible by group_size");
        }
        let (scale_experts, scale_n, scale_k) = weight_scales.dims3()?;
        if (scale_experts, scale_n, scale_k) != (num_experts, size_n, size_k / group_size) {
            candle_core::bail!(
                "invalid WNA16 scale shape: expected [{num_experts}, {size_n}, {}], got {:?}",
                size_k / group_size,
                weight_scales.dims()
            );
        }
        if weight_scales.dtype() != DType::F32 {
            candle_core::bail!(
                "WNA16 weight_scales must be F32 (got {:?}); load with DType::F32",
                weight_scales.dtype()
            );
        }
        let dtype = input.dtype();
        if !matches!(dtype, DType::F16 | DType::BF16) {
            candle_core::bail!("WNA16 MoE only supports F16/BF16 input, got {dtype:?}");
        }
        if !matches!(bits, 4 | 8) {
            candle_core::bail!("WNA16 MoE Metal only supports 4/8-bit weights, got {bits}");
        }

        let zero_point = if legacy_gptq {
            (1usize << (bits - 1)) - 1
        } else {
            1usize << (bits - 1)
        };

        let dev = input.device();
        let metal_dev = match dev {
            candle_core::Device::Metal(d) => d,
            _ => candle_core::bail!("moe_gemm_wna16: expected Metal device"),
        };

        let output = Tensor::zeros((size_m, size_n), dtype, dev)?;

        {
            let (input_s, input_l) = input.storage_and_layout();
            let input_ms = match &*input_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("input must be metal"),
            };
            let (w_s, w_l) = weights.storage_and_layout();
            let w_ms = match &*w_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("weights must be metal"),
            };
            let (ws_s, ws_l) = weight_scales.storage_and_layout();
            let ws_ms = match &*ws_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("weight_scales must be metal"),
            };
            let (st_s, st_l) = sorted_token_ids.storage_and_layout();
            let st_ms = match &*st_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("sorted_token_ids must be metal"),
            };
            let (ei_s, ei_l) = experts_ids.storage_and_layout();
            let ei_ms = match &*ei_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("expert_ids must be metal"),
            };

            let tw_buf_pair = if let Some(tw) = topk_weights {
                let (tw_s, tw_l) = tw.storage_and_layout();
                let tw_ms = match &*tw_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("topk_weights must be metal"),
                };
                Some((
                    tw_ms.buffer().clone(),
                    tw_l.start_offset() * tw.dtype().size_in_bytes(),
                ))
            } else {
                None
            };

            let (output_s, output_l) = output.storage_and_layout();
            let output_ms = match &*output_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("output must be metal"),
            };

            let tw_ref = tw_buf_pair
                .as_ref()
                .map(|(buf, off)| (buf as &metal::Buffer, *off));

            crate::metal_kernels::call_wna16_moe_gemm(
                metal_dev.device(),
                metal_dev.command_encoder()?.as_ref(),
                crate::metal_kernels::Kernels::default(),
                dtype,
                input_ms.buffer(),
                input_l.start_offset() * dtype.size_in_bytes(),
                w_ms.buffer(),
                w_l.start_offset() * weights.dtype().size_in_bytes(),
                ws_ms.buffer(),
                ws_l.start_offset() * weight_scales.dtype().size_in_bytes(),
                st_ms.buffer(),
                st_l.start_offset() * sorted_token_ids.dtype().size_in_bytes(),
                ei_ms.buffer(),
                ei_l.start_offset() * experts_ids.dtype().size_in_bytes(),
                tw_ref,
                output_ms.buffer(),
                output_l.start_offset() * dtype.size_in_bytes(),
                num_experts as i32,
                topk as i32,
                size_m as i32,
                size_n as i32,
                size_k as i32,
                bits as i32,
                group_size as i32,
                zero_point as i32,
                is_prefill,
            )
            .map_err(candle_core::Error::wrap)?;
        }

        return Ok(output);
    }

    #[cfg(not(feature = "metal"))]
    {
        let _ = (
            input,
            weights,
            weight_scales,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            bits,
            group_size,
            is_prefill,
            legacy_gptq,
        );
        candle_core::bail!("moe_gemm_wna16 is not implemented on this platform!")
    }
}

/// MoE GEMM with FP8 weights and block-wise scales.
///
/// # Arguments
/// * `input` - Input tensor [size_m, size_k] in F16/BF16
/// * `weights` - FP8 weights as U8 tensor [num_experts, size_n, size_k]
/// * `weight_scales` - Block-wise scales [num_experts, scale_n_dim, scale_k_dim] in F32
/// * `topk_weights` - Optional per-token gating weights [size_m]
/// * `sorted_token_ids` - Sorted token indices [size_m]
/// * `experts_ids` - Expert IDs [size_m]
/// * `topk` - Number of experts per token
/// * `block_size_n` - Block size in N dimension for scales
/// * `block_size_k` - Block size in K dimension for scales
/// * `is_prefill` - Whether this is prefill (uses WMMA) or decode (uses GEMV)
#[cfg(feature = "cuda")]
pub fn moe_gemm_fp8(
    input: &Tensor,
    weights: &Tensor,       // U8 tensor for FP8 weights
    weight_scales: &Tensor, // F32 tensor for scales
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    block_size_n: usize,
    block_size_k: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core as candle;
    use candle_core::cuda_backend::WrapErr;
    use candle_core::DType;
    use half::{bf16, f16};

    fn cuda_fwd<
        T: candle::cuda_backend::CudaDType + candle::cuda_backend::cudarc::driver::DeviceRepr,
    >(
        input: &Tensor,
        weights: &Tensor,
        weight_scales: &Tensor,
        topk_weights: &Option<Tensor>,
        sorted_token_ids: &Tensor,
        experts_ids: &Tensor,
        topk: usize,
        block_size_n: usize,
        block_size_k: usize,
        is_prefill: bool,
    ) -> Result<Tensor> {
        let (input_rows, size_k1) = input.dims2()?;
        let size_m = if topk_weights.is_none() {
            input_rows * topk
        } else {
            input_rows
        };
        let (num_experts, size_n, size_k) = weights.dims3()?;
        assert!(
            size_k == size_k1,
            "input {:?} and weight {:?} last dim mismatch!",
            size_k1,
            size_k
        );

        // Validate weight dtype is U8 (FP8)
        assert!(
            weights.dtype() == DType::U8,
            "moe_gemm_fp8 expects U8 weights for FP8, got {:?}",
            weights.dtype()
        );

        assert!(
            weight_scales.dtype() == DType::F32,
            "moe_gemm_fp8 expects f32 scales, got {:?}",
            weight_scales.dtype()
        );

        let input_dtype = input.dtype();
        let dev = input.device().as_cuda_device()?;
        #[cfg(feature = "cutlass")]
        let sm_version = crate::cuda_utils::sm_version(dev).unwrap_or(0) as i32;
        let data_type = match input_dtype {
            DType::F16 => 0,
            DType::BF16 => 1,
            _ => {
                candle_core::bail!("moe_gemm_fp8 only accepts f16/bf16 inputs!")
            }
        };

        let (input, _) = input.storage_and_layout();
        let input = match &*input {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<T>()?,
            _ => candle::bail!("input must be a cuda tensor"),
        };

        let (weights, _) = weights.storage_and_layout();
        let weights = match &*weights {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u8>()?,
            _ => candle::bail!("weights must be a cuda tensor"),
        };

        let (weight_scales, _) = weight_scales.storage_and_layout();
        let weight_scales = match &*weight_scales {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
            _ => candle::bail!("weight_scales must be a cuda tensor"),
        };

        let (sorted_token_ids, _) = sorted_token_ids.storage_and_layout();
        let sorted_token_ids = match &*sorted_token_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("sorted_token_ids must be a cuda tensor"),
        };

        let (experts_ids, _) = experts_ids.storage_and_layout();
        let experts_ids = match &*experts_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("experts_ids must be a cuda tensor"),
        };

        let topk_weights_ptr = if let Some(topk_weights) = &topk_weights {
            let (topk_weights, _) = topk_weights.storage_and_layout();
            let topk_weights = match &*topk_weights {
                candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => candle::bail!("topk_weights must be a cuda tensor"),
            };
            *topk_weights.device_ptr() as *const f32
        } else {
            std::ptr::null() as *const f32
        };

        #[cfg(feature = "cutlass")]
        let use_cutlass = sm_version >= 90 && block_size_n == 128 && block_size_k == 128;
        #[cfg(not(feature = "cutlass"))]
        let use_cutlass = false;

        if use_cutlass && (is_prefill || size_m > 128) {
            #[cfg(feature = "cutlass")]
            {
                let k_blocks = (size_k + block_size_k - 1) / block_size_k;
                let num_groups_per_row = k_blocks;
                let num_groups = (input_rows * num_groups_per_row) as i32;

                // SM100+ (Blackwell) requires column-major scale layout (UMMA::Major::MN)
                // SM90 (Hopper) requires row-major scale layout (GMMA::Major::K)
                let is_column_major_scales = sm_version >= 100;

                // Quantization and gather fill these buffers on the same stream.
                // The launch strides below select the scale layout for each SM.
                let input_q = unsafe { dev.alloc::<u8>(input_rows * size_k).w()? };
                let input_scale = unsafe { dev.alloc::<f32>(input_rows * k_blocks).w()? };
                let rep_a_q = unsafe { dev.alloc::<u8>(size_m * size_k).w()? };
                let rep_a_scales = unsafe { dev.alloc::<f32>(size_m * k_blocks).w()? };
                // Keep the result in FP32 until routing and conversion are complete.
                let rep_out = unsafe { dev.alloc::<f32>(size_m * size_n).w()? };
                let output = unsafe { dev.alloc::<T>(size_m * size_n).w()? };
                let map_divisor = if topk_weights.is_none() {
                    topk as i32
                } else {
                    1
                };

                // Get scale stride for quantization kernel
                let input_scale_stride = if is_column_major_scales {
                    input_rows as i32 // Column-major stride
                } else {
                    num_groups_per_row as i32 // Row-major stride
                };

                let expert_counts = unsafe { dev.alloc::<i32>(num_experts).w()? };
                let expert_offsets = unsafe { dev.alloc::<i32>(num_experts + 1).w()? };

                let stream = *dev.cu_stream() as i64;
                use core::ffi::c_void;
                unsafe {
                    ffi::fp8_quantize_per_token_group_launch(
                        *input.device_ptr() as *const c_void,
                        *input_q.device_ptr() as *mut c_void,
                        *input_scale.device_ptr() as *mut f32,
                        num_groups as i32,
                        128,
                        num_groups_per_row as i32,
                        input_scale_stride,
                        data_type == 0,
                        is_column_major_scales,
                        stream as i64,
                    );

                    ffi::moe_fp8_shuffle_rows_u8(
                        *input_q.device_ptr() as *const u8,
                        *sorted_token_ids.device_ptr() as *const i32,
                        *rep_a_q.device_ptr() as *mut u8,
                        input_rows as i64,
                        size_m as i64,
                        size_k as i64,
                        map_divisor,
                        stream as i64,
                    );

                    // Use strided shuffle for column-major scales (SM100+ Blackwell)
                    // or regular shuffle for row-major scales (SM90)
                    if is_column_major_scales {
                        ffi::moe_fp8_shuffle_rows_f32_strided(
                            *input_scale.device_ptr() as *const f32,
                            *sorted_token_ids.device_ptr() as *const i32,
                            *rep_a_scales.device_ptr() as *mut f32,
                            input_rows as i64,
                            size_m as i64,
                            num_groups_per_row as i64,
                            input_rows as i64, // src_row_stride (column-major)
                            size_m as i64,     // dst_row_stride (column-major)
                            map_divisor,
                            stream as i64,
                        );
                    } else {
                        ffi::moe_fp8_shuffle_rows_f32(
                            *input_scale.device_ptr() as *const f32,
                            *sorted_token_ids.device_ptr() as *const i32,
                            *rep_a_scales.device_ptr() as *mut f32,
                            input_rows as i64,
                            size_m as i64,
                            num_groups_per_row as i64,
                            map_divisor,
                            stream as i64,
                        );
                    }

                    ffi::calculate_expert_offsets(
                        *experts_ids.device_ptr() as *const i32,
                        *expert_counts.device_ptr() as *mut i32,
                        *expert_offsets.device_ptr() as *mut i32,
                        num_experts as i32,
                        size_m as i32,
                        stream as i64,
                    );

                    if data_type == 0 {
                        ffi::moe_fp8_grouped_gemm_f32(
                            *rep_a_q.device_ptr() as *const u8,
                            *weights.device_ptr() as *const u8,
                            *rep_a_scales.device_ptr() as *const f32,
                            *weight_scales.device_ptr() as *const f32,
                            *expert_offsets.device_ptr() as *const i32,
                            num_experts as i32,
                            size_m as i32,
                            size_n as i32,
                            size_k as i32,
                            block_size_n as i32,
                            block_size_k as i32,
                            sm_version as i32,
                            *rep_out.device_ptr() as *mut f32,
                            stream as i64,
                        );
                        ffi::moe_fp8_scatter_rows_f32_to_f16(
                            *rep_out.device_ptr() as *const f32,
                            *sorted_token_ids.device_ptr() as *const i32,
                            *output.device_ptr() as *mut c_void,
                            size_m as i64,
                            size_m as i64,
                            size_n as i64,
                            topk_weights_ptr,
                            stream as i64,
                        );
                    } else {
                        ffi::moe_fp8_grouped_gemm_f32(
                            *rep_a_q.device_ptr() as *const u8,
                            *weights.device_ptr() as *const u8,
                            *rep_a_scales.device_ptr() as *const f32,
                            *weight_scales.device_ptr() as *const f32,
                            *expert_offsets.device_ptr() as *const i32,
                            num_experts as i32,
                            size_m as i32,
                            size_n as i32,
                            size_k as i32,
                            block_size_n as i32,
                            block_size_k as i32,
                            sm_version as i32,
                            *rep_out.device_ptr() as *mut f32,
                            stream as i64,
                        );
                        ffi::moe_fp8_scatter_rows_f32_to_bf16(
                            *rep_out.device_ptr() as *const f32,
                            *sorted_token_ids.device_ptr() as *const i32,
                            *output.device_ptr() as *mut c_void,
                            size_m as i64,
                            size_m as i64,
                            size_n as i64,
                            topk_weights_ptr,
                            stream as i64,
                        );
                    }
                }

                let output = candle::CudaStorage::wrap_cuda_slice(output, dev.clone());
                let output = Tensor::from_storage(candle::Storage::Cuda(output), (size_m, size_n))?;
                return Ok(output);
            }
        }

        let output = unsafe { dev.alloc::<T>(size_m * size_n) }.w()?;

        let stream = *dev.cu_stream() as i64;
        use core::ffi::c_void;

        unsafe {
            if is_prefill || size_m > 128 {
                let expert_counts = dev.alloc::<u32>(num_experts).w()?;
                let expert_offsets = dev.alloc::<u32>(num_experts + 1).w()?;
                ffi::moe_gemm_wmma_fp8(
                    *input.device_ptr() as *const c_void,
                    *weights.device_ptr() as *const u8,
                    *weight_scales.device_ptr() as *const f32,
                    *sorted_token_ids.device_ptr() as *const i32,
                    *experts_ids.device_ptr() as *const i32,
                    topk_weights_ptr,
                    *output.device_ptr() as *mut c_void,
                    *expert_counts.device_ptr() as *mut i32,
                    *expert_offsets.device_ptr() as *mut i32,
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    block_size_n as i32,
                    block_size_k as i32,
                    data_type as i32,
                    is_prefill,
                    stream as i64,
                );
            } else {
                ffi::moe_gemv_fp8(
                    *input.device_ptr() as *const c_void,
                    *weights.device_ptr() as *const u8,
                    *weight_scales.device_ptr() as *const f32,
                    *sorted_token_ids.device_ptr() as *const i32,
                    *experts_ids.device_ptr() as *const i32,
                    topk_weights_ptr,
                    *output.device_ptr() as *mut c_void,
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    block_size_n as i32,
                    block_size_k as i32,
                    data_type as i32,
                    stream as i64,
                );
            }
        }

        let output = candle::CudaStorage::wrap_cuda_slice(output, dev.clone());
        let output = Tensor::from_storage(candle::Storage::Cuda(output), (size_m, size_n))?;

        Ok(output)
    }

    match input.dtype() {
        DType::F16 => cuda_fwd::<f16>(
            input,
            weights,
            weight_scales,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            block_size_n,
            block_size_k,
            is_prefill,
        ),
        DType::BF16 => cuda_fwd::<bf16>(
            input,
            weights,
            weight_scales,
            topk_weights,
            sorted_token_ids,
            experts_ids,
            topk,
            block_size_n,
            block_size_k,
            is_prefill,
        ),
        _ => {
            candle_core::bail!("moe_gemm_fp8 only accepts f16/bf16 inputs!")
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_fp8(
    input: &Tensor,
    weights: &Tensor,
    weight_scales: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    block_size_n: usize,
    block_size_k: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    #[cfg(feature = "metal")]
    {
        use candle_core::{DType, Storage};

        let dev = input.device();
        let dtype = input.dtype();
        let metal_dev = match dev {
            candle_core::Device::Metal(d) => d,
            _ => candle_core::bail!("moe_gemm_fp8: expected Metal device"),
        };

        let (input_rows, size_k1) = input.dims2()?;
        let size_m = if topk_weights.is_none() {
            input_rows * topk
        } else {
            input_rows
        };
        let (num_experts, size_n, size_k) = weights.dims3()?;
        assert!(
            size_k == size_k1,
            "input {:?} and weight {:?} last dim mismatch!",
            size_k1,
            size_k
        );
        assert!(
            weights.dtype() == DType::U8,
            "moe_gemm_fp8 expects U8 weights for FP8, got {:?}",
            weights.dtype()
        );
        assert!(
            weight_scales.dtype() == DType::F32,
            "moe_gemm_fp8 expects f32 scales, got {:?}",
            weight_scales.dtype()
        );

        let output = Tensor::zeros((size_m, size_n), dtype, dev)?;

        {
            let (input_s, input_l) = input.storage_and_layout();
            let input_ms = match &*input_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("input must be metal"),
            };

            let (w_s, w_l) = weights.storage_and_layout();
            let w_ms = match &*w_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("weights must be metal"),
            };

            let (ws_s, ws_l) = weight_scales.storage_and_layout();
            let ws_ms = match &*ws_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("weight_scales must be metal"),
            };

            let (st_s, st_l) = sorted_token_ids.storage_and_layout();
            let st_ms = match &*st_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("sorted_token_ids must be metal"),
            };

            let (ei_s, ei_l) = experts_ids.storage_and_layout();
            let ei_ms = match &*ei_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("expert_ids must be metal"),
            };

            let tw_buf_pair = if let Some(tw) = topk_weights {
                let (tw_s, tw_l) = tw.storage_and_layout();
                let tw_ms = match &*tw_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("topk_weights must be metal"),
                };
                Some((
                    tw_ms.buffer().clone(),
                    tw_l.start_offset() * tw.dtype().size_in_bytes(),
                ))
            } else {
                None
            };

            let (output_s, output_l) = output.storage_and_layout();
            let output_ms = match &*output_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("output must be metal"),
            };

            let tw_ref = tw_buf_pair
                .as_ref()
                .map(|(buf, off)| (buf as &metal::Buffer, *off));

            let encoder = metal_dev.command_encoder()?;
            crate::metal_kernels::call_fp8_moe_gemm(
                metal_dev.device(),
                encoder.as_ref(),
                crate::metal_kernels::Kernels::default(),
                dtype,
                input_ms.buffer(),
                input_l.start_offset() * dtype.size_in_bytes(),
                w_ms.buffer(),
                w_l.start_offset() * weights.dtype().size_in_bytes(),
                ws_ms.buffer(),
                ws_l.start_offset() * weight_scales.dtype().size_in_bytes(),
                st_ms.buffer(),
                st_l.start_offset() * sorted_token_ids.dtype().size_in_bytes(),
                ei_ms.buffer(),
                ei_l.start_offset() * experts_ids.dtype().size_in_bytes(),
                tw_ref,
                output_ms.buffer(),
                output_l.start_offset() * dtype.size_in_bytes(),
                num_experts as i32,
                topk as i32,
                size_m as i32,
                size_n as i32,
                size_k as i32,
                block_size_n as i32,
                block_size_k as i32,
                is_prefill,
            )
            .map_err(candle_core::Error::wrap)?;
        }

        return Ok(output);
    }

    #[cfg(not(feature = "metal"))]
    candle_core::bail!("moe_gemm_fp8 is not implemented on this platform!")
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_nvfp4(
    input: &Tensor,
    weights: &Tensor,
    weight_scales: &Tensor,
    weight_global_scales: &Tensor,
    input_scales: Option<&Tensor>,
    biases: Option<&Tensor>,
    indices: &Tensor,
    pre_sorted: Option<(&Tensor, &Tensor)>,
    is_prefill: bool,
    topk_weights: Option<&Tensor>,
    weight_scales_swizzled: Option<&Tensor>,
    weight_half_scales: Option<&Tensor>,
) -> Result<Tensor> {
    use candle_core::{DType, Storage};

    #[cfg(not(feature = "cutlass"))]
    let _ = (input_scales, weight_scales_swizzled);

    fn cuda_ptr(s: &Storage, dtype: DType) -> candle_core::Result<u64> {
        match s {
            Storage::Cuda(c) => match dtype {
                DType::F16 => Ok(*c.as_cuda_slice::<half::f16>()?.device_ptr()),
                DType::BF16 => Ok(*c.as_cuda_slice::<half::bf16>()?.device_ptr()),
                DType::U8 => Ok(*c.as_cuda_slice::<u8>()?.device_ptr()),
                DType::U32 => Ok(*c.as_cuda_slice::<u32>()?.device_ptr()),
                DType::F32 => Ok(*c.as_cuda_slice::<f32>()?.device_ptr()),
                _ => candle_core::bail!("unsupported dtype {:?}", dtype),
            },
            _ => candle_core::bail!("tensor must be on CUDA"),
        }
    }

    let input = if input.is_contiguous() {
        input.clone()
    } else {
        input.contiguous()?
    };
    let weights = if weights.is_contiguous() {
        weights.clone()
    } else {
        weights.contiguous()?
    };
    let weight_scales = if weight_scales.is_contiguous() {
        weight_scales.clone()
    } else {
        weight_scales.contiguous()?
    };
    let weight_global_scales = if weight_global_scales.is_contiguous() {
        weight_global_scales.clone()
    } else {
        weight_global_scales.contiguous()?
    };
    let indices = if indices.is_contiguous() {
        indices.clone()
    } else {
        indices.contiguous()?
    };

    let indices_dims = indices.dims();
    if indices_dims.len() != 2 {
        candle_core::bail!(
            "moe_gemm_nvfp4: expected indices rank 2 [num_tokens, topk], got {:?}",
            indices_dims
        );
    }
    let num_tokens = indices_dims[0];
    let topk = indices_dims[1];

    let input_dims = input.dims();
    let (k, input_has_topk_dim) = match input_dims {
        [t, kk] => {
            if *t != num_tokens {
                candle_core::bail!(
                    "moe_gemm_nvfp4: input/indices mismatch: input tokens={t}, indices tokens={num_tokens}"
                );
            }
            (*kk, false)
        }
        [t, tk, kk] => {
            if *t != num_tokens || *tk != topk {
                candle_core::bail!(
                    "moe_gemm_nvfp4: input/indices mismatch: input={input_dims:?}, indices={indices_dims:?}"
                );
            }
            (*kk, true)
        }
        _ => candle_core::bail!(
            "moe_gemm_nvfp4: expected input rank 2 or 3, got {:?}",
            input_dims
        ),
    };

    if k % crate::nvfp4_linear::NVFP4_BLOCK_SIZE != 0 {
        candle_core::bail!(
            "moe_gemm_nvfp4: K must be divisible by {}, got K={k}",
            crate::nvfp4_linear::NVFP4_BLOCK_SIZE
        );
    }

    let w_dims = weights.dims();
    if w_dims.len() != 3 {
        candle_core::bail!(
            "moe_gemm_nvfp4: expected weights rank 3 [E, N, K/2], got {:?}",
            w_dims
        );
    }
    let num_experts = w_dims[0];
    let n = w_dims[1];
    if w_dims[2] != k / 2 {
        candle_core::bail!(
            "moe_gemm_nvfp4: weights shape mismatch, expected [E, N, K/2]=[{}, {}, {}], got {:?}",
            num_experts,
            n,
            k / 2,
            w_dims
        );
    }

    let dtype = input.dtype();
    if !matches!(dtype, DType::F16 | DType::BF16) {
        candle_core::bail!("moe_gemm_nvfp4 only accepts f16/bf16 inputs");
    }

    let dev = input.device();
    let cuda_dev = dev.as_cuda_device()?;

    // Optional per-half (gate/up) weight global scales, shape [E, 2]. Null when
    // the caller uses a single per-expert scale.
    let half_scales_ptr: *const f32 = match weight_half_scales {
        Some(hs) => {
            let (hs_s, _) = hs.storage_and_layout();
            cuda_ptr(&hs_s, DType::F32)? as *const f32
        }
        None => std::ptr::null(),
    };

    // During prefill, sort by expert and dispatch to grouped kernels:
    // hardware FP4 (SM100+) or software WMMA (SM80+).
    // Prefill never uses CUDA graphs, so thrust-based expert offset is safe.
    if is_prefill {
        use crate::sort::ArgSortOp;

        let (sorted_expert_ids, sorted_token_ids) = if let Some((stids, seids)) = pre_sorted {
            (seids.clone(), stids.clone())
        } else {
            let flat_indices = indices.flatten_all()?.contiguous()?;
            flat_indices.sort(true)?
        };
        let total_slots = num_tokens * topk;

        #[cfg(feature = "cutlass")]
        {
            let sm = crate::cuda_utils::sm_version(cuda_dev).unwrap_or(0);
            if sm >= 100 && n % 32 == 0 && k % 32 == 0 {
                let routed_input = if input_has_topk_dim {
                    input.reshape((num_tokens * topk, k))?
                } else {
                    input.clone()
                };

                let topk_w_opt = topk_weights.cloned();
                let output = moe_gemm_nvfp4_hardware(
                    &routed_input,
                    &weights,
                    &weight_scales,
                    &weight_global_scales,
                    input_scales,
                    &topk_w_opt,
                    &sorted_token_ids,
                    &sorted_expert_ids,
                    topk,
                    is_prefill,
                    weight_scales_swizzled,
                )?;
                return output.reshape((num_tokens, topk, n));
            }
        }

        // WMMA grouped MoE path (SM80+): compute expert offsets on GPU.
        let sorted_expert_ids_u32 = sorted_expert_ids.to_dtype(DType::U32)?;
        let sorted_token_ids_u32 = sorted_token_ids.to_dtype(DType::U32)?;
        let expert_counts_t = Tensor::zeros((num_experts,), DType::U32, dev)?;
        let expert_offsets_t = Tensor::zeros((num_experts + 1,), DType::U32, dev)?;
        {
            let stream = *cuda_dev.cu_stream() as i64;
            let (seids_s, _) = sorted_expert_ids_u32.storage_and_layout();
            let (ec_s, _) = expert_counts_t.storage_and_layout();
            let (eo_s, _) = expert_offsets_t.storage_and_layout();
            unsafe {
                ffi::calculate_expert_offsets(
                    cuda_ptr(&seids_s, DType::U32)? as *const i32,
                    cuda_ptr(&ec_s, DType::U32)? as *mut i32,
                    cuda_ptr(&eo_s, DType::U32)? as *mut i32,
                    num_experts as i32,
                    total_slots as i32,
                    stream,
                );
            }
        }

        let routed_input = if input_has_topk_dim {
            input.reshape((num_tokens * topk, k))?
        } else {
            input.clone()
        };

        let output = Tensor::zeros((num_tokens * topk, n), dtype, dev)?;
        {
            let stream = *cuda_dev.cu_stream() as i64;
            let (input_s, _) = routed_input.storage_and_layout();
            let (weights_s, _) = weights.storage_and_layout();
            let (scales_s, _) = weight_scales.storage_and_layout();
            let (gscales_s, _) = weight_global_scales.storage_and_layout();
            let (stids_s, _) = sorted_token_ids_u32.storage_and_layout();
            let (eoffs_s, _) = expert_offsets_t.storage_and_layout();
            let (output_s, _) = output.storage_and_layout();

            let topk_w_ptr = if let Some(tw) = topk_weights {
                let (tw_s, _) = tw.storage_and_layout();
                cuda_ptr(&tw_s, DType::F32)? as *const f32
            } else {
                std::ptr::null()
            };

            let force_lut = crate::nvfp4_force_lut();
            unsafe {
                match dtype {
                    DType::F16 => ffi::nvfp4_moe_gemm_wmma_f16(
                        cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void,
                        cuda_ptr(&weights_s, DType::U8)? as *const u8,
                        cuda_ptr(&scales_s, DType::U8)? as *const u8,
                        cuda_ptr(&gscales_s, DType::F32)? as *const f32,
                        half_scales_ptr,
                        cuda_ptr(&stids_s, DType::U32)? as *const i32,
                        cuda_ptr(&eoffs_s, DType::U32)? as *const i32,
                        topk_w_ptr,
                        cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void,
                        num_experts as i32,
                        topk as i32,
                        total_slots as i32,
                        n as i32,
                        k as i32,
                        input_has_topk_dim,
                        force_lut,
                        stream,
                    ),
                    DType::BF16 => ffi::nvfp4_moe_gemm_wmma_bf16(
                        cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void,
                        cuda_ptr(&weights_s, DType::U8)? as *const u8,
                        cuda_ptr(&scales_s, DType::U8)? as *const u8,
                        cuda_ptr(&gscales_s, DType::F32)? as *const f32,
                        half_scales_ptr,
                        cuda_ptr(&stids_s, DType::U32)? as *const i32,
                        cuda_ptr(&eoffs_s, DType::U32)? as *const i32,
                        topk_w_ptr,
                        cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void,
                        num_experts as i32,
                        topk as i32,
                        total_slots as i32,
                        n as i32,
                        k as i32,
                        input_has_topk_dim,
                        force_lut,
                        stream,
                    ),
                    _ => unreachable!(),
                }
            }
        }

        return output.reshape((num_tokens, topk, n));
    }

    let output = Tensor::zeros((num_tokens, topk, n), dtype, dev)?;
    {
        let stream = *cuda_dev.cu_stream() as i64;
        let force_lut = crate::nvfp4_force_lut();

        let (input_s, _) = input.storage_and_layout();
        let (weights_s, _) = weights.storage_and_layout();
        let (scales_s, _) = weight_scales.storage_and_layout();
        let (gscales_s, _) = weight_global_scales.storage_and_layout();
        let (indices_s, _) = indices.storage_and_layout();
        let (output_s, _) = output.storage_and_layout();

        let topk_w_ptr = if let Some(tw) = topk_weights {
            let (tw_s, _) = tw.storage_and_layout();
            cuda_ptr(&tw_s, DType::F32)? as *const f32
        } else {
            std::ptr::null()
        };

        let biases_ptr = if let Some(b) = biases {
            let (b_s, _) = b.storage_and_layout();
            cuda_ptr(&b_s, b.dtype())? as *const std::ffi::c_void
        } else {
            std::ptr::null()
        };

        unsafe {
            match dtype {
                DType::F16 => ffi::nvfp4_indexed_moe_gemm_f16(
                    cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void,
                    cuda_ptr(&weights_s, DType::U8)? as *const u8,
                    cuda_ptr(&scales_s, DType::U8)? as *const u8,
                    cuda_ptr(&gscales_s, DType::F32)? as *const f32,
                    half_scales_ptr,
                    biases_ptr,
                    cuda_ptr(&indices_s, DType::U32)? as *const u32,
                    topk_w_ptr,
                    cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void,
                    num_tokens as i32,
                    topk as i32,
                    num_experts as i32,
                    n as i32,
                    k as i32,
                    biases.is_some(),
                    input_has_topk_dim,
                    force_lut,
                    stream,
                ),
                DType::BF16 => ffi::nvfp4_indexed_moe_gemm_bf16(
                    cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void,
                    cuda_ptr(&weights_s, DType::U8)? as *const u8,
                    cuda_ptr(&scales_s, DType::U8)? as *const u8,
                    cuda_ptr(&gscales_s, DType::F32)? as *const f32,
                    half_scales_ptr,
                    biases_ptr,
                    cuda_ptr(&indices_s, DType::U32)? as *const u32,
                    topk_w_ptr,
                    cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void,
                    num_tokens as i32,
                    topk as i32,
                    num_experts as i32,
                    n as i32,
                    k as i32,
                    biases.is_some(),
                    input_has_topk_dim,
                    force_lut,
                    stream,
                ),
                _ => unreachable!(),
            }
        }
    }

    Ok(output)
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_nvfp4(
    input: &Tensor,
    weights: &Tensor,
    weight_scales: &Tensor,
    weight_global_scales: &Tensor,
    _input_scales: Option<&Tensor>,
    _biases: Option<&Tensor>,
    indices: &Tensor,
    _pre_sorted: Option<(&Tensor, &Tensor)>,
    _is_prefill: bool,
    topk_weights: Option<&Tensor>,
    _weight_scales_swizzled: Option<&Tensor>,
    _weight_half_scales: Option<&Tensor>,
) -> Result<Tensor> {
    use candle_core::DType;

    let input = if input.is_contiguous() {
        input.clone()
    } else {
        input.contiguous()?
    };
    let weights = if weights.is_contiguous() {
        weights.clone()
    } else {
        weights.contiguous()?
    };
    let weight_scales = if weight_scales.is_contiguous() {
        weight_scales.clone()
    } else {
        weight_scales.contiguous()?
    };
    let weight_global_scales = if weight_global_scales.is_contiguous() {
        weight_global_scales.clone()
    } else {
        weight_global_scales.contiguous()?
    };
    let indices = if indices.is_contiguous() {
        indices.clone()
    } else {
        indices.contiguous()?
    };

    let indices_dims = indices.dims();
    if indices_dims.len() != 2 {
        candle_core::bail!(
            "moe_gemm_nvfp4: expected indices rank 2 [num_tokens, topk], got {:?}",
            indices_dims
        );
    }
    let num_tokens = indices_dims[0];
    let topk = indices_dims[1];

    let input_dims = input.dims();
    let (k, input_has_topk_dim) = match input_dims {
        [t, kk] => {
            if *t != num_tokens {
                candle_core::bail!(
                    "moe_gemm_nvfp4: input/indices mismatch: input tokens={t}, indices tokens={num_tokens}"
                );
            }
            (*kk, false)
        }
        [t, tk, kk] => {
            if *t != num_tokens || *tk != topk {
                candle_core::bail!(
                    "moe_gemm_nvfp4: input/indices mismatch: input={input_dims:?}, indices={indices_dims:?}"
                );
            }
            (*kk, true)
        }
        _ => candle_core::bail!(
            "moe_gemm_nvfp4: expected input rank 2 or 3, got {:?}",
            input_dims
        ),
    };

    if k % crate::nvfp4_linear::NVFP4_BLOCK_SIZE != 0 {
        candle_core::bail!(
            "moe_gemm_nvfp4: K must be divisible by {}, got K={k}",
            crate::nvfp4_linear::NVFP4_BLOCK_SIZE
        );
    }

    let w_dims = weights.dims();
    if w_dims.len() != 3 {
        candle_core::bail!(
            "moe_gemm_nvfp4: expected weights rank 3 [E, N, K/2], got {:?}",
            w_dims
        );
    }
    let num_experts = w_dims[0];
    let n = w_dims[1];
    if w_dims[2] != k / 2 {
        candle_core::bail!(
            "moe_gemm_nvfp4: weights shape mismatch, expected [E, N, K/2]=[{}, {}, {}], got {:?}",
            num_experts,
            n,
            k / 2,
            w_dims
        );
    }

    let dtype = input.dtype();
    if !matches!(dtype, DType::F16 | DType::BF16) {
        candle_core::bail!("moe_gemm_nvfp4 only accepts f16/bf16 inputs");
    }

    let dev = input.device();

    match dev {
        #[cfg(feature = "metal")]
        candle_core::Device::Metal(metal_dev) => {
            use candle_core::Storage;

            let reuse_topk = !input_has_topk_dim && topk <= 8;

            let output = Tensor::zeros((num_tokens, topk, n), dtype, dev)?;

            {
                let (input_s, input_l) = input.storage_and_layout();
                let input_ms = match &*input_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("input must be metal"),
                };
                let (weights_s, weights_l) = weights.storage_and_layout();
                let weights_ms = match &*weights_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("weights must be metal"),
                };
                let (scales_s, scales_l) = weight_scales.storage_and_layout();
                let scales_ms = match &*scales_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("weight_scales must be metal"),
                };
                let (gscales_s, gscales_l) = weight_global_scales.storage_and_layout();
                let gscales_ms = match &*gscales_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("weight_global_scales must be metal"),
                };
                let (indices_s, indices_l) = indices.storage_and_layout();
                let indices_ms = match &*indices_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("indices must be metal"),
                };
                let (output_s, _) = output.storage_and_layout();
                let output_ms = match &*output_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("output must be metal"),
                };

                let tw_opt = if let Some(tw) = topk_weights {
                    let tw_f32 = tw.to_dtype(candle_core::DType::F32)?;
                    let (tw_s, tw_l) = tw_f32.storage_and_layout();
                    let tw_ms = match &*tw_s {
                        Storage::Metal(s) => s,
                        _ => candle_core::bail!("topk_weights must be metal"),
                    };
                    Some((
                        tw_f32.clone(),
                        tw_ms.buffer().clone(),
                        tw_l.start_offset() * std::mem::size_of::<f32>(),
                    ))
                } else {
                    None
                };

                let x = (
                    input_ms.buffer(),
                    input_l.start_offset() * dtype.size_in_bytes(),
                );
                let w = (
                    weights_ms.buffer(),
                    weights_l.start_offset() * weights.dtype().size_in_bytes(),
                );
                let sc = (
                    scales_ms.buffer(),
                    scales_l.start_offset() * weight_scales.dtype().size_in_bytes(),
                );
                let gs = (
                    gscales_ms.buffer(),
                    gscales_l.start_offset() * weight_global_scales.dtype().size_in_bytes(),
                );
                let idx = (
                    indices_ms.buffer(),
                    indices_l.start_offset() * indices.dtype().size_in_bytes(),
                );

                let tw_arg = tw_opt
                    .as_ref()
                    .map(|(_, buf, off)| (buf as &metal::Buffer, *off));

                metal_kernels::call_nvfp4_moe_gemm(
                    metal_dev.device(),
                    metal_dev.command_encoder()?.as_ref(),
                    metal_kernels::Kernels::default(),
                    dtype,
                    x,
                    w,
                    sc,
                    gs,
                    idx,
                    tw_arg,
                    output_ms.buffer(),
                    num_tokens,
                    topk,
                    num_experts,
                    n,
                    k,
                    input_has_topk_dim,
                    reuse_topk,
                )
                .map_err(candle_core::Error::wrap)?;
            }

            Ok(output)
        }
        _ => candle_core::bail!("moe_gemm_nvfp4: unsupported backend (need CUDA or Metal)"),
    }
}

#[cfg(all(feature = "cuda", feature = "cutlass"))]
#[allow(clippy::too_many_arguments)]
/// Routed NVFP4 MoE GEMM.
///
/// This mirrors the FP8 MoE contract: the caller provides expert-grouped
/// `sorted_token_ids` and `experts_ids` so the kernel wrapper does not need to
/// rebuild routing from raw `topk_ids`.
pub fn moe_gemm_nvfp4_hardware(
    input: &Tensor,
    weights: &Tensor,
    weight_scales: &Tensor,
    weight_global_scales: &Tensor,
    input_scales: Option<&Tensor>,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    _is_prefill: bool,
    pre_swizzled_weight_scales: Option<&Tensor>,
) -> Result<Tensor> {
    use candle_core::{DType, Storage};

    fn cuda_ptr(s: &Storage, dtype: DType) -> candle_core::Result<u64> {
        match s {
            Storage::Cuda(c) => match dtype {
                DType::F16 => Ok(*c.as_cuda_slice::<half::f16>()?.device_ptr()),
                DType::BF16 => Ok(*c.as_cuda_slice::<half::bf16>()?.device_ptr()),
                DType::U8 => Ok(*c.as_cuda_slice::<u8>()?.device_ptr()),
                DType::U32 => Ok(*c.as_cuda_slice::<u32>()?.device_ptr()),
                DType::F32 => Ok(*c.as_cuda_slice::<f32>()?.device_ptr()),
                _ => candle_core::bail!("unsupported dtype {:?}", dtype),
            },
            _ => candle_core::bail!("tensor must be on CUDA"),
        }
    }

    let input = if input.is_contiguous() {
        input.clone()
    } else {
        input.contiguous()?
    };
    let weights = if weights.is_contiguous() {
        weights.clone()
    } else {
        weights.contiguous()?
    };
    let weight_scales = if weight_scales.is_contiguous() {
        weight_scales.clone()
    } else {
        weight_scales.contiguous()?
    };
    let weight_global_scales = if weight_global_scales.is_contiguous() {
        weight_global_scales.clone()
    } else {
        weight_global_scales.contiguous()?
    };
    let sorted_token_ids = if sorted_token_ids.is_contiguous() {
        sorted_token_ids.clone()
    } else {
        sorted_token_ids.contiguous()?
    };
    let experts_ids = if experts_ids.is_contiguous() {
        experts_ids.clone()
    } else {
        experts_ids.contiguous()?
    };

    let (input_rows, k) = input.dims2()?;
    let (num_experts, n, packed_k) = weights.dims3()?;
    if packed_k != k / 2 {
        candle_core::bail!(
            "moe_gemm_nvfp4: weights shape mismatch, expected [E, N, K/2]=[{}, {}, {}], got {:?}",
            num_experts,
            n,
            k / 2,
            weights.dims()
        );
    }
    if k % crate::nvfp4_linear::NVFP4_BLOCK_SIZE != 0 {
        candle_core::bail!(
            "moe_gemm_nvfp4: K must be divisible by {}, got K={k}",
            crate::nvfp4_linear::NVFP4_BLOCK_SIZE
        );
    }

    let size_m = sorted_token_ids.elem_count();
    if sorted_token_ids.elem_count() != size_m || experts_ids.elem_count() != size_m {
        candle_core::bail!(
            "moe_gemm_nvfp4: routed tensors must have {} elements, got sorted={} experts={}",
            size_m,
            sorted_token_ids.elem_count(),
            experts_ids.elem_count()
        );
    }
    let map_divisor = if input_rows == size_m {
        1
    } else if input_rows * topk == size_m {
        topk as i32
    } else {
        candle_core::bail!(
            "moe_gemm_nvfp4_hardware: input rows {} are incompatible with routed size {} and topk {}",
            input_rows,
            size_m,
            topk
        );
    };

    let dtype = input.dtype();
    if !matches!(dtype, DType::F16 | DType::BF16) {
        candle_core::bail!("moe_gemm_nvfp4_hardware only accepts f16/bf16 inputs");
    }

    let dev = input.device();
    let cuda_dev = dev.as_cuda_device()?;
    let sm = crate::cuda_utils::sm_version(cuda_dev).unwrap_or(0);
    if sm < 100 {
        candle_core::bail!(
            "moe_gemm_nvfp4_hardware requires Blackwell (sm100+), got sm{}",
            sm
        );
    }

    let stream = *cuda_dev.cu_stream() as i64;
    let k_scale = k / crate::nvfp4_linear::NVFP4_BLOCK_SIZE;
    let k_scale_padded = pad_to(k_scale, 4);
    let n_padded = pad_to(n, 128);
    let total_sf_rows_capacity = size_m + 127 * num_experts;
    let dtype_bytes = dtype.size_in_bytes();

    let gathered_bytes = size_m * k * dtype_bytes;
    let act_packed_bytes = size_m * (k / 2);
    let act_scales_bytes = total_sf_rows_capacity * k_scale_padded;
    // Keep the grouped GEMM result in FP32.  The hardware path applies the
    // per-expert alpha in CUTLASS and the top-k route weight during scatter;
    // storing either intermediate in F16/BF16 introduces a second rounding
    // step and diverges from the FP32 reference for valid NVFP4 results.
    let rep_out_bytes = size_m * n * std::mem::size_of::<f32>();
    let output_bytes = size_m * n * dtype_bytes;
    let metadata_bytes = 1;

    let pool = get_moe_activation_pool(
        cuda_dev,
        gathered_bytes,
        act_packed_bytes,
        act_scales_bytes,
        rep_out_bytes,
        output_bytes,
        metadata_bytes,
    )?;

    let expert_counts_t = Tensor::zeros((num_experts,), DType::U32, dev)?;
    let expert_offsets_t = Tensor::zeros((num_experts + 1,), DType::U32, dev)?;
    let sf_offsets_t = Tensor::zeros((num_experts,), DType::U32, dev)?;
    let problem_sizes_t = Tensor::zeros((num_experts * 3,), DType::U32, dev)?;
    let alphas_t = Tensor::zeros((num_experts,), DType::F32, dev)?;
    let input_scale_invs_t = Tensor::zeros((num_experts,), DType::F32, dev)?;

    {
        let (experts_ids_s, _) = experts_ids.storage_and_layout();
        let (expert_counts_s, _) = expert_counts_t.storage_and_layout();
        let (expert_offsets_s, _) = expert_offsets_t.storage_and_layout();
        unsafe {
            ffi::calculate_expert_offsets(
                cuda_ptr(&experts_ids_s, DType::U32)? as *const i32,
                cuda_ptr(&expert_counts_s, DType::U32)? as *mut i32,
                cuda_ptr(&expert_offsets_s, DType::U32)? as *mut i32,
                num_experts as i32,
                size_m as i32,
                stream,
            );
        }
    }

    {
        let (expert_offsets_s, _) = expert_offsets_t.storage_and_layout();
        let (weight_global_scales_s, _) = weight_global_scales.storage_and_layout();
        let (sf_offsets_s, _) = sf_offsets_t.storage_and_layout();
        let (problem_sizes_s, _) = problem_sizes_t.storage_and_layout();
        let (alphas_s, _) = alphas_t.storage_and_layout();
        let (input_scale_invs_s, _) = input_scale_invs_t.storage_and_layout();
        let input_scales_ffi_ptr = if let Some(scales) = input_scales {
            let (scales_s, _) = scales.storage_and_layout();
            cuda_ptr(&scales_s, DType::F32)? as *const f32
        } else {
            std::ptr::null()
        };
        unsafe {
            ffi::nvfp4_moe_build_metadata(
                cuda_ptr(&expert_offsets_s, DType::U32)? as *const i32,
                cuda_ptr(&weight_global_scales_s, DType::F32)? as *const f32,
                input_scales_ffi_ptr,
                cuda_ptr(&sf_offsets_s, DType::U32)? as *mut i32,
                cuda_ptr(&problem_sizes_s, DType::U32)? as *mut i32,
                cuda_ptr(&alphas_s, DType::F32)? as *mut f32,
                cuda_ptr(&input_scale_invs_s, DType::F32)? as *mut f32,
                num_experts as i32,
                n as i32,
                k as i32,
                stream,
            );
        }
    }

    let gathered_ptr = pool.gathered_ptr;
    {
        let (input_s, _) = input.storage_and_layout();
        let (sorted_s, _) = sorted_token_ids.storage_and_layout();
        unsafe {
            match dtype {
                DType::F16 => ffi::nvfp4_moe_gather_f16(
                    cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void,
                    gathered_ptr as *mut std::ffi::c_void,
                    cuda_ptr(&sorted_s, DType::U32)? as *const i32,
                    size_m as i32,
                    k as i32,
                    map_divisor,
                    stream,
                ),
                DType::BF16 => ffi::nvfp4_moe_gather_bf16(
                    cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void,
                    gathered_ptr as *mut std::ffi::c_void,
                    cuda_ptr(&sorted_s, DType::U32)? as *const i32,
                    size_m as i32,
                    k as i32,
                    map_divisor,
                    stream,
                ),
                _ => unreachable!(),
            }
        }
    }

    // Optional: raise per-expert scales to max(online_amax/6, calibrated).
    // Off by default — see nvfp4_online_scale() / XINFER_NVFP4_ONLINE_SCALE.
    if crate::nvfp4_online_scale() {
        let (expert_offsets_s, _) = expert_offsets_t.storage_and_layout();
        let (weight_global_scales_s, _) = weight_global_scales.storage_and_layout();
        let (alphas_s, _) = alphas_t.storage_and_layout();
        let (input_scale_invs_s, _) = input_scale_invs_t.storage_and_layout();
        unsafe {
            match dtype {
                DType::F16 => ffi::nvfp4_moe_compute_online_scales_f16(
                    gathered_ptr as *const std::ffi::c_void,
                    cuda_ptr(&expert_offsets_s, DType::U32)? as *const i32,
                    cuda_ptr(&weight_global_scales_s, DType::F32)? as *const f32,
                    cuda_ptr(&alphas_s, DType::F32)? as *mut f32,
                    cuda_ptr(&input_scale_invs_s, DType::F32)? as *mut f32,
                    num_experts as i32,
                    k as i32,
                    stream,
                ),
                DType::BF16 => ffi::nvfp4_moe_compute_online_scales_bf16(
                    gathered_ptr as *const std::ffi::c_void,
                    cuda_ptr(&expert_offsets_s, DType::U32)? as *const i32,
                    cuda_ptr(&weight_global_scales_s, DType::F32)? as *const f32,
                    cuda_ptr(&alphas_s, DType::F32)? as *mut f32,
                    cuda_ptr(&input_scale_invs_s, DType::F32)? as *mut f32,
                    num_experts as i32,
                    k as i32,
                    stream,
                ),
                _ => unreachable!(),
            }
        }
    }

    let act_packed_ptr = pool.act_packed_ptr;
    let act_scales_ptr = pool.act_scales_ptr;
    {
        let (input_scale_invs_s, _) = input_scale_invs_t.storage_and_layout();
        let (expert_offsets_s, _) = expert_offsets_t.storage_and_layout();
        let (sf_offsets_s, _) = sf_offsets_t.storage_and_layout();
        unsafe {
            match dtype {
                DType::F16 => ffi::nvfp4_quantize_activation_grouped_f16(
                    gathered_ptr as *const std::ffi::c_void,
                    act_packed_ptr as *mut std::ffi::c_void,
                    act_scales_ptr as *mut std::ffi::c_void,
                    cuda_ptr(&input_scale_invs_s, DType::F32)? as *const f32,
                    cuda_ptr(&expert_offsets_s, DType::U32)? as *const i32,
                    cuda_ptr(&sf_offsets_s, DType::U32)? as *const i32,
                    size_m as i32,
                    num_experts as i32,
                    k as i32,
                    k_scale_padded as i32,
                    stream,
                ),
                DType::BF16 => ffi::nvfp4_quantize_activation_grouped_bf16(
                    gathered_ptr as *const std::ffi::c_void,
                    act_packed_ptr as *mut std::ffi::c_void,
                    act_scales_ptr as *mut std::ffi::c_void,
                    cuda_ptr(&input_scale_invs_s, DType::F32)? as *const f32,
                    cuda_ptr(&expert_offsets_s, DType::U32)? as *const i32,
                    cuda_ptr(&sf_offsets_s, DType::U32)? as *const i32,
                    size_m as i32,
                    num_experts as i32,
                    k as i32,
                    k_scale_padded as i32,
                    stream,
                ),
                _ => unreachable!(),
            }
        }
    }

    let wss_owned;
    let weight_scales_swizzled = if let Some(pre) = pre_swizzled_weight_scales {
        pre
    } else {
        wss_owned = Tensor::zeros((num_experts, n_padded, k_scale_padded), DType::U8, dev)?;
        {
            let (ws_s, _) = weight_scales.storage_and_layout();
            let (wss_s, _) = wss_owned.storage_and_layout();
            let ws_base = cuda_ptr(&ws_s, DType::U8)?;
            let wss_base = cuda_ptr(&wss_s, DType::U8)?;
            for e in 0..num_experts {
                let src_offset = (e * n * k_scale) as u64;
                let dst_offset = (e * n_padded * k_scale_padded) as u64;
                unsafe {
                    ffi::nvfp4_swizzle_weight_scales(
                        (ws_base + src_offset) as *const std::ffi::c_void,
                        (wss_base + dst_offset) as *mut std::ffi::c_void,
                        n as i32,
                        k_scale as i32,
                        n_padded as i32,
                        k_scale_padded as i32,
                        stream,
                    );
                }
            }
        }
        &wss_owned
    };

    let rep_out_ptr = pool.rep_out_ptr;
    {
        let (weights_s, _) = weights.storage_and_layout();
        let (wss_s, _) = weight_scales_swizzled.storage_and_layout();
        let (alphas_s, _) = alphas_t.storage_and_layout();
        let (eo_s, _) = expert_offsets_t.storage_and_layout();
        let (sfo_s, _) = sf_offsets_t.storage_and_layout();
        let (ps_s, _) = problem_sizes_t.storage_and_layout();
        let (workspace_ptr, workspace_bytes) = get_moe_cutlass_workspace(cuda_dev, 0)?;
        unsafe {
            let ret = ffi::nvfp4_cutlass_moe_gemm_f32(
                rep_out_ptr as *mut std::ffi::c_void,
                act_packed_ptr as *const std::ffi::c_void,
                cuda_ptr(&weights_s, DType::U8)? as *const std::ffi::c_void,
                act_scales_ptr as *const std::ffi::c_void,
                cuda_ptr(&wss_s, DType::U8)? as *const std::ffi::c_void,
                cuda_ptr(&alphas_s, DType::F32)? as *const f32,
                cuda_ptr(&eo_s, DType::U32)? as *const i32,
                cuda_ptr(&sfo_s, DType::U32)? as *const i32,
                cuda_ptr(&ps_s, DType::U32)? as *const i32,
                num_experts as i32,
                size_m as i32,
                n as i32,
                k as i32,
                workspace_ptr,
                workspace_bytes as i64,
                stream,
            );
            if ret != 0 {
                candle_core::bail!("nvfp4_cutlass_moe_gemm failed with error code {}", ret);
            }
        }
    }

    let output = Tensor::zeros((size_m, n), dtype, dev)?;
    {
        let (sorted_s, _) = sorted_token_ids.storage_and_layout();
        let (output_s, _) = output.storage_and_layout();
        let weights_ffi_ptr = if let Some(t) = topk_weights {
            let (s, _) = t.storage_and_layout();
            cuda_ptr(&s, DType::F32)? as *const f32
        } else {
            std::ptr::null()
        };
        unsafe {
            match dtype {
                DType::F16 => ffi::moe_fp8_scatter_rows_f32_to_f16(
                    rep_out_ptr as *const f32,
                    cuda_ptr(&sorted_s, DType::U32)? as *const i32,
                    cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void,
                    size_m as i64,
                    size_m as i64,
                    n as i64,
                    weights_ffi_ptr,
                    stream,
                ),
                DType::BF16 => ffi::moe_fp8_scatter_rows_f32_to_bf16(
                    rep_out_ptr as *const f32,
                    cuda_ptr(&sorted_s, DType::U32)? as *const i32,
                    cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void,
                    size_m as i64,
                    size_m as i64,
                    n as i64,
                    weights_ffi_ptr,
                    stream,
                ),
                _ => unreachable!(),
            }
        }
    }

    Ok(output)
}

#[cfg(not(all(feature = "cuda", feature = "cutlass")))]
#[allow(clippy::too_many_arguments)]
pub fn moe_gemm_nvfp4_hardware(
    _: &Tensor,
    _: &Tensor,
    _: &Tensor,
    _: &Tensor,
    _: Option<&Tensor>,
    _: &Option<Tensor>,
    _: &Tensor,
    _: &Tensor,
    _: usize,
    _: bool,
    _: Option<&Tensor>,
) -> Result<Tensor> {
    candle_core::bail!("moe_gemm_nvfp4_hardware is not implemented on this platform!")
}

/// MXFP4 MoE GEMM.
///
/// `is_prefill` selects the kernel path: prefill uses the grouped WMMA GEMM
/// (which internally allocates scratch memory via `cudaMallocAsync` and is
/// therefore incompatible with CUDA graph capture), while decode uses the
/// indexed dot-product kernel that is graph-safe.
#[allow(clippy::too_many_arguments)]
#[allow(unused)]
pub fn moe_gemm_mxfp4(
    input: &Tensor,
    weights: &Tensor,
    weight_scales: &Tensor,
    biases: Option<&Tensor>,
    indices: &Tensor,
    is_prefill: bool,
    topk_weights: Option<&Tensor>,
) -> Result<Tensor> {
    let input = if input.is_contiguous() {
        input.clone()
    } else {
        input.contiguous()?
    };
    let weights = if weights.is_contiguous() {
        weights.clone()
    } else {
        weights.contiguous()?
    };
    let weight_scales = if weight_scales.is_contiguous() {
        weight_scales.clone()
    } else {
        weight_scales.contiguous()?
    };
    let indices = if indices.is_contiguous() {
        indices.clone()
    } else {
        indices.contiguous()?
    };

    let indices_dims = indices.dims();
    if indices_dims.len() != 2 {
        candle_core::bail!(
            "moe_gemm_mxfp4: expected indices rank 2 [num_tokens, topk], got {:?}",
            indices_dims
        );
    }
    let num_tokens = indices_dims[0];
    let topk = indices_dims[1];

    let input_dims = input.dims();
    let (k, input_has_topk_dim) = match input_dims {
        [t, kk] => {
            if *t != num_tokens {
                candle_core::bail!(
                    "moe_gemm_mxfp4: input/indices mismatch: input tokens={t}, indices tokens={num_tokens}"
                );
            }
            (*kk, false)
        }
        [t, tk, kk] => {
            if *t != num_tokens || *tk != topk {
                candle_core::bail!(
                    "moe_gemm_mxfp4: input/indices mismatch: input={input_dims:?}, indices={indices_dims:?}"
                );
            }
            (*kk, true)
        }
        _ => candle_core::bail!(
            "moe_gemm_mxfp4: expected input rank 2 or 3, got {:?}",
            input_dims
        ),
    };

    if k % crate::mxfp4_linear::MXFP4_BLOCK_SIZE != 0 {
        candle_core::bail!(
            "moe_gemm_mxfp4: K must be divisible by {}, got K={k}",
            crate::mxfp4_linear::MXFP4_BLOCK_SIZE
        );
    }

    let w_dims = weights.dims();
    if w_dims.len() != 3 {
        candle_core::bail!(
            "moe_gemm_mxfp4: expected weights rank 3 [E, N, K/2], got {:?}",
            w_dims
        );
    }
    let num_experts = w_dims[0];
    let n = w_dims[1];

    if w_dims[2] != k / 2 {
        candle_core::bail!(
            "moe_gemm_mxfp4: weights shape mismatch, expected [E, N, K/2]=[{}, {}, {}], got {:?}",
            num_experts,
            n,
            k / 2,
            w_dims
        );
    }

    let dev = input.device();
    let dtype = input.dtype();

    match dev {
        #[cfg(feature = "cuda")]
        candle_core::Device::Cuda(cuda_dev) => {
            use candle_core::{DType, Storage};

            fn cuda_ptr(s: &Storage, dtype: DType) -> candle_core::Result<u64> {
                match s {
                    Storage::Cuda(c) => match dtype {
                        DType::F16 => Ok(*c.as_cuda_slice::<half::f16>()?.device_ptr()),
                        DType::BF16 => Ok(*c.as_cuda_slice::<half::bf16>()?.device_ptr()),
                        DType::U8 => Ok(*c.as_cuda_slice::<u8>()?.device_ptr()),
                        DType::U32 => Ok(*c.as_cuda_slice::<u32>()?.device_ptr()),
                        DType::F32 => Ok(*c.as_cuda_slice::<f32>()?.device_ptr()),
                        _ => candle_core::bail!("unsupported dtype {:?}", dtype),
                    },
                    _ => candle_core::bail!("tensor must be on CUDA"),
                }
            }

            let has_bias = biases.is_some();
            let output = Tensor::zeros((num_tokens, topk, n), dtype, dev)?;

            {
                let (input_s, _) = input.storage_and_layout();
                let (weights_s, _) = weights.storage_and_layout();
                let (scales_s, _) = weight_scales.storage_and_layout();
                let (indices_s, _) = indices.storage_and_layout();
                let (output_s, _) = output.storage_and_layout();

                let input_ptr = cuda_ptr(&input_s, dtype)? as *const std::ffi::c_void;
                let weights_ptr = cuda_ptr(&weights_s, DType::U8)? as *const u8;
                let scales_ptr = cuda_ptr(&scales_s, DType::U8)? as *const u8;
                let indices_ptr = cuda_ptr(&indices_s, DType::U32)? as *const u32;
                let output_ptr = cuda_ptr(&output_s, dtype)? as *mut std::ffi::c_void;

                let biases_ptr = if let Some(b) = biases {
                    let (b_s, _) = b.storage_and_layout();
                    cuda_ptr(&b_s, b.dtype())? as *const std::ffi::c_void
                } else {
                    std::ptr::null()
                };

                let topk_w_ptr = if let Some(tw) = topk_weights {
                    let (tw_s, _) = tw.storage_and_layout();
                    cuda_ptr(&tw_s, DType::F32)? as *const f32
                } else {
                    std::ptr::null()
                };

                let stream = *cuda_dev.cu_stream() as i64;

                unsafe {
                    match dtype {
                        DType::F16 => {
                            if is_prefill {
                                ffi::mxfp4_moe_grouped_gemm_wmma_f16(
                                    input_ptr,
                                    weights_ptr,
                                    scales_ptr,
                                    biases_ptr,
                                    indices_ptr,
                                    output_ptr,
                                    topk_w_ptr,
                                    num_tokens as i32,
                                    topk as i32,
                                    num_experts as i32,
                                    n as i32,
                                    k as i32,
                                    has_bias,
                                    input_has_topk_dim,
                                    stream,
                                );
                            } else {
                                ffi::mxfp4_indexed_moe_gemm_f16(
                                    input_ptr,
                                    weights_ptr,
                                    scales_ptr,
                                    biases_ptr,
                                    indices_ptr,
                                    output_ptr,
                                    num_tokens as i32,
                                    topk as i32,
                                    num_experts as i32,
                                    n as i32,
                                    k as i32,
                                    has_bias,
                                    input_has_topk_dim,
                                    stream,
                                );
                            }
                        }
                        DType::BF16 => {
                            if is_prefill {
                                ffi::mxfp4_moe_grouped_gemm_wmma_bf16(
                                    input_ptr,
                                    weights_ptr,
                                    scales_ptr,
                                    biases_ptr,
                                    indices_ptr,
                                    output_ptr,
                                    topk_w_ptr,
                                    num_tokens as i32,
                                    topk as i32,
                                    num_experts as i32,
                                    n as i32,
                                    k as i32,
                                    has_bias,
                                    input_has_topk_dim,
                                    stream,
                                );
                            } else {
                                ffi::mxfp4_indexed_moe_gemm_bf16(
                                    input_ptr,
                                    weights_ptr,
                                    scales_ptr,
                                    biases_ptr,
                                    indices_ptr,
                                    output_ptr,
                                    num_tokens as i32,
                                    topk as i32,
                                    num_experts as i32,
                                    n as i32,
                                    k as i32,
                                    has_bias,
                                    input_has_topk_dim,
                                    stream,
                                );
                            }
                        }
                        _ => {
                            candle_core::bail!("moe_gemm_mxfp4 CUDA: unsupported dtype {:?}", dtype)
                        }
                    }
                }
            }

            if !is_prefill {
                if let Some(tw) = topk_weights {
                    let tw = tw.to_dtype(dtype)?.unsqueeze(candle_core::D::Minus1)?;
                    return Ok(output.broadcast_mul(&tw)?);
                }
            }
            Ok(output)
        }

        #[cfg(feature = "metal")]
        candle_core::Device::Metal(metal_dev) => {
            use candle_core::Storage;

            let reuse_topk = !input_has_topk_dim && topk <= 8;
            let output = Tensor::zeros((num_tokens, topk, n), dtype, dev)?;

            {
                let (input_s, input_l) = input.storage_and_layout();
                let input_ms = match &*input_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("input must be metal"),
                };
                let (weights_s, weights_l) = weights.storage_and_layout();
                let weights_ms = match &*weights_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("weights must be metal"),
                };
                let (scales_s, scales_l) = weight_scales.storage_and_layout();
                let scales_ms = match &*scales_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("weight_scales must be metal"),
                };
                let (indices_s, indices_l) = indices.storage_and_layout();
                let indices_ms = match &*indices_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("indices must be metal"),
                };
                let (output_s, _) = output.storage_and_layout();
                let output_ms = match &*output_s {
                    Storage::Metal(s) => s,
                    _ => candle_core::bail!("output must be metal"),
                };

                let tw_opt = if let Some(tw) = topk_weights {
                    let tw_f32 = tw.to_dtype(candle_core::DType::F32)?;
                    let (tw_s, tw_l) = tw_f32.storage_and_layout();
                    let tw_ms = match &*tw_s {
                        Storage::Metal(s) => s,
                        _ => candle_core::bail!("topk_weights must be metal"),
                    };
                    Some((
                        tw_f32.clone(),
                        tw_ms.buffer().clone(),
                        tw_l.start_offset() * std::mem::size_of::<f32>(),
                    ))
                } else {
                    None
                };

                let x = (
                    input_ms.buffer(),
                    input_l.start_offset() * dtype.size_in_bytes(),
                );
                let w = (
                    weights_ms.buffer(),
                    weights_l.start_offset() * weights.dtype().size_in_bytes(),
                );
                let sc = (
                    scales_ms.buffer(),
                    scales_l.start_offset() * weight_scales.dtype().size_in_bytes(),
                );
                let idx = (
                    indices_ms.buffer(),
                    indices_l.start_offset() * indices.dtype().size_in_bytes(),
                );

                let tw_arg = tw_opt
                    .as_ref()
                    .map(|(_, buf, off)| (buf as &metal::Buffer, *off));

                if let Some(biases) = biases {
                    let biases = if biases.is_contiguous() {
                        biases.clone()
                    } else {
                        biases.contiguous()?
                    };
                    let (bias_s, bias_l) = biases.storage_and_layout();
                    let bias_ms = match &*bias_s {
                        Storage::Metal(s) => s,
                        _ => candle_core::bail!("biases must be metal"),
                    };
                    let bias_buf = (
                        bias_ms.buffer(),
                        bias_l.start_offset() * biases.dtype().size_in_bytes(),
                    );

                    metal_kernels::call_mxfp4_moe_gemm(
                        metal_dev.device(),
                        metal_dev.command_encoder()?.as_ref(),
                        metal_kernels::Kernels::default(),
                        dtype,
                        x,
                        w,
                        sc,
                        bias_buf,
                        idx,
                        tw_arg,
                        output_ms.buffer(),
                        num_tokens,
                        topk,
                        num_experts,
                        n,
                        k,
                        true,
                        input_has_topk_dim,
                        reuse_topk,
                    )
                    .map_err(candle_core::Error::wrap)?;
                } else {
                    let dummy_biases = (input_ms.buffer(), 0usize);

                    metal_kernels::call_mxfp4_moe_gemm(
                        metal_dev.device(),
                        metal_dev.command_encoder()?.as_ref(),
                        metal_kernels::Kernels::default(),
                        dtype,
                        x,
                        w,
                        sc,
                        dummy_biases,
                        idx,
                        tw_arg,
                        output_ms.buffer(),
                        num_tokens,
                        topk,
                        num_experts,
                        n,
                        k,
                        false,
                        input_has_topk_dim,
                        reuse_topk,
                    )
                    .map_err(candle_core::Error::wrap)?;
                }
            }

            Ok(output)
        }
        _ => candle_core::bail!("moe_gemm_mxfp4: unsupported backend (need CUDA or Metal)"),
    }
}

#[cfg(feature = "metal")]
pub fn moe_gemm(
    input: &Tensor,
    weights: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    use candle_core as candle;
    use candle_core::{DType, Storage};

    let (input_rows, size_k1) = input.dims2()?;
    let size_m = if topk_weights.is_none() {
        input_rows * topk
    } else {
        input_rows
    };
    let (num_experts, size_n, size_k) = weights.dims3()?;
    assert!(
        size_k == size_k1,
        "input {:?} and weight {:?} last dim mismatch!",
        size_k1,
        size_k
    );

    let dtype = input.dtype();
    if dtype != DType::F16 && dtype != DType::BF16 {
        candle_core::bail!(
            "moe_gemm on Metal only supports f16/bf16 inputs, got {:?}",
            dtype
        );
    }

    let dev = input.device();
    // See moe_gemm_gguf: allocate before fetching the command buffer.
    let output = Tensor::zeros((size_m, size_n), dtype, dev)?;

    let metal_dev = dev.as_metal_device()?;
    {
        let (input_s, input_l) = input.storage_and_layout();
        let input_s = match &*input_s {
            Storage::Metal(s) => s,
            _ => candle::bail!("input must be a metal tensor"),
        };

        let (weights_s, weights_l) = weights.storage_and_layout();
        let weights_s = match &*weights_s {
            Storage::Metal(s) => s,
            _ => candle::bail!("weights must be a metal tensor"),
        };

        let (sti_s, sti_l) = sorted_token_ids.storage_and_layout();
        let sti_s = match &*sti_s {
            Storage::Metal(s) => s,
            _ => candle::bail!("sorted_token_ids must be a metal tensor"),
        };

        let (eid_s, eid_l) = experts_ids.storage_and_layout();
        let eid_s = match &*eid_s {
            Storage::Metal(s) => s,
            _ => candle::bail!("experts_ids must be a metal tensor"),
        };

        let topk_weights_buf = if let Some(tw) = topk_weights {
            let (tw_s, tw_l) = tw.storage_and_layout();
            let tw_s = match &*tw_s {
                Storage::Metal(s) => s,
                _ => candle::bail!("topk_weights must be a metal tensor"),
            };
            Some((
                tw_s.buffer().clone(),
                tw_l.start_offset() * tw.dtype().size_in_bytes(),
            ))
        } else {
            None
        };

        let (output_s, output_l) = output.storage_and_layout();
        let output_s = match &*output_s {
            Storage::Metal(s) => s,
            _ => candle::bail!("output must be a metal tensor"),
        };

        let tw_ref = topk_weights_buf
            .as_ref()
            .map(|(buf, off)| (buf as &metal::Buffer, *off));

        let encoder = metal_dev.command_encoder()?;
        metal_kernels::call_moe_gemm(
            metal_dev.device(),
            encoder.as_ref(),
            metal_kernels::Kernels::default(),
            dtype,
            input_s.buffer(),
            input_l.start_offset() * dtype.size_in_bytes(),
            weights_s.buffer(),
            weights_l.start_offset() * dtype.size_in_bytes(),
            sti_s.buffer(),
            sti_l.start_offset() * sorted_token_ids.dtype().size_in_bytes(),
            eid_s.buffer(),
            eid_l.start_offset() * experts_ids.dtype().size_in_bytes(),
            tw_ref,
            output_s.buffer(),
            output_l.start_offset() * dtype.size_in_bytes(),
            num_experts as i32,
            topk as i32,
            size_m as i32,
            size_n as i32,
            size_k as i32,
            is_prefill,
        )
        .map_err(candle_core::Error::wrap)?;
    }

    Ok(output)
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub fn moe_gemm(
    _: &Tensor,
    _: &Tensor,
    _: &Option<Tensor>,
    _: &Tensor,
    _: &Tensor,
    _: usize,
    _: bool,
) -> Result<Tensor> {
    candle_core::bail!("moe_gemm is not implemented on this platform!")
}

#[cfg(feature = "cuda")]
pub fn moe_gemm_gguf(
    input: &Tensor,
    weights: &QTensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: candle_core::DType,
) -> Result<Tensor> {
    if weights.dtype().is_extended_gguf() {
        return crate::gguf_linear::extended_cuda(
            input,
            weights,
            Some((sorted_token_ids, experts_ids, topk_weights.as_ref(), topk)),
        );
    }
    use candle::cuda_backend::cudarc::driver::DevicePtr;
    use candle_core as candle;
    use candle_core::cuda_backend::WrapErr;
    use candle_core::quantized::GgmlDType;
    use candle_core::DType;
    use half::{bf16, f16};

    fn cuda_fwd(
        input: &Tensor,
        weights: &QTensor,
        topk_weights: &Option<Tensor>,
        sorted_token_ids: &Tensor,
        experts_ids: &Tensor,
        topk: usize,
        is_prefill: bool,
        dtype: DType,
    ) -> Result<Tensor> {
        let (mut size_m, size_k) = input.dims2()?;
        if topk_weights.is_none() {
            size_m *= topk;
        }
        let (num_experts, size_n, size_k1) = weights.shape().dims3()?;
        assert!(
            size_k == size_k1,
            "input {:?} and weight {:?} last dim mismatch!",
            size_k,
            size_k1,
        );
        let dev = input.device().as_cuda_device()?;

        // Q8_0: 0, Q4K: 1, Q2K: 2, Q3K: 3, Q5K: 4, Q6K: 5,
        // IQ2_XXS: 6, IQ2_XS: 7, IQ3_XXS: 8, IQ4_XS: 9,
        // IQ1_S: 10, IQ4_NL: 11, IQ3_S: 12, IQ2_S: 13, IQ1_M: 14.
        let gguf_dtype = match weights.dtype() {
            GgmlDType::Q8_0 => 0,
            GgmlDType::Q4K => 1,
            GgmlDType::Q2K => 2,
            GgmlDType::Q3K => 3,
            GgmlDType::Q5K => 4,
            GgmlDType::Q6K => 5,
            GgmlDType::IQ2_XXS => 6,
            GgmlDType::IQ2_XS => 7,
            GgmlDType::IQ3_XXS => 8,
            GgmlDType::IQ4_XS => 9,
            GgmlDType::IQ1_S => 10,
            GgmlDType::IQ4_NL => 11,
            GgmlDType::IQ3_S => 12,
            GgmlDType::IQ2_S => 13,
            GgmlDType::IQ1_M => 14,
            _ => {
                candle_core::bail!(
                    "moe_gemm_gguf `ISQ` does not support {:?} weights",
                    weights.dtype()
                )
            }
        };

        let weight_ptr = weights.device_ptr()?;

        let topk_weights_ptr = if let Some(topk_weights) = &topk_weights {
            let (topk_weights, _) = topk_weights.storage_and_layout();
            let topk_weights = match &*topk_weights {
                candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                _ => candle::bail!("topk_weights must be a cuda tensor"),
            };
            *topk_weights.device_ptr() as *const f32
        } else {
            std::ptr::null() as *const f32
        };

        let (sorted_token_ids, _) = sorted_token_ids.storage_and_layout();
        let sorted_token_ids = match &*sorted_token_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("sorted_token_ids must be a cuda tensor"),
        };
        let (experts_ids, _) = experts_ids.storage_and_layout();
        let experts_ids = match &*experts_ids {
            candle::Storage::Cuda(c) => c.as_cuda_slice::<u32>()?,
            _ => candle::bail!("experts_ids must be a cuda tensor"),
        };

        let output = unsafe { dev.alloc::<f32>(size_m * size_n) }.w()?;
        let stream = *dev.cu_stream() as i64;
        use core::ffi::c_void;

        assert!(size_k % 8 == 0, "size_k must divisible by 8");
        unsafe {
            // Every GGUF type accepted above has a WMMA specialization.
            if is_prefill {
                let input = input.to_dtype(dtype)?;
                let (input, _) = input.storage_and_layout();
                let (input_ptr, input_dtype) = match &*input {
                    candle::Storage::Cuda(c) => {
                        if dtype == DType::F16 {
                            (*c.as_cuda_slice::<f16>()?.device_ptr() as *const c_void, 0)
                        } else {
                            (*c.as_cuda_slice::<bf16>()?.device_ptr() as *const c_void, 1)
                        }
                    }
                    _ => candle::bail!("input must be a cuda tensor"),
                };
                ffi::moe_gemm_gguf_prefill(
                    input_ptr,               // [size_m or size_m/topk, size_k]
                    weight_ptr as *const u8, // [num_experts, size_n, size_k]
                    *sorted_token_ids.device_ptr() as *const i32,
                    *experts_ids.device_ptr() as *const i32,
                    topk_weights_ptr,
                    *output.device_ptr() as *mut c_void, // [size_m, size_n]
                    num_experts as i32,
                    topk as i32,
                    size_m as i32,
                    size_n as i32,
                    size_k as i32,
                    input_dtype as i32,
                    gguf_dtype as i32, // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5 (for weight)
                    stream as i64,
                );
            } else {
                let (input, _) = input.storage_and_layout();
                let input = match &*input {
                    candle::Storage::Cuda(c) => c.as_cuda_slice::<f32>()?,
                    _ => candle::bail!("input must be a cuda tensor"),
                };

                // Use optimized small-M kernel for batch size < 8 (decode scenarios)
                if size_m <= 8 {
                    ffi::moe_gemm_gguf_small_m(
                        *input.device_ptr() as *const f32, // [size_m or size_m/topk, size_k]
                        weight_ptr as *const c_void,       // [num_experts, size_n, size_k]
                        *sorted_token_ids.device_ptr() as *const i32,
                        *experts_ids.device_ptr() as *const i32,
                        topk_weights_ptr,
                        *output.device_ptr() as *mut c_void, // [size_m, size_n]
                        num_experts as i32,
                        topk as i32,
                        size_m as i32,
                        size_n as i32,
                        size_k as i32,
                        gguf_dtype as i32, // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5 (for weight)
                        stream as i64,
                    );
                } else {
                    ffi::moe_gemm_gguf(
                        *input.device_ptr() as *const f32, // [size_m or size_m/topk, size_k]
                        weight_ptr as *const c_void,       // [num_experts, size_n, size_k]
                        *sorted_token_ids.device_ptr() as *const i32,
                        *experts_ids.device_ptr() as *const i32,
                        topk_weights_ptr,
                        *output.device_ptr() as *mut c_void, // [size_m, size_n]
                        num_experts as i32,
                        topk as i32,
                        size_m as i32,
                        size_n as i32,
                        size_k as i32,
                        gguf_dtype as i32, // Q8_0: 0, Q4K: 1, Q2K: 2, Q3k: 3,  Q5K: 4, Q6K: 5 (for weight)
                        stream as i64,
                    );
                }
            }
        }

        let output = candle::CudaStorage::wrap_cuda_slice(output, dev.clone());
        let output = Tensor::from_storage(candle::Storage::Cuda(output), (size_m, size_n))?;

        Ok(output)
    }

    if input.dtype() != DType::F32
        && !(is_prefill
            && input.dtype() == DType::BF16
            && dtype == DType::BF16
            && input.is_contiguous()
            && input.layout().start_offset() == 0)
    {
        candle_core::bail!("GGUF experts require FP32 or contiguous BF16 prefill inputs");
    }
    cuda_fwd(
        input,
        weights,
        topk_weights,
        sorted_token_ids,
        experts_ids,
        topk,
        is_prefill,
        dtype,
    )
}

#[cfg(feature = "metal")]
pub fn moe_gemm_gguf(
    input: &Tensor,
    weights: &QTensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    is_prefill: bool,
    dtype: candle_core::DType,
) -> Result<Tensor> {
    use candle_core::quantized::GgmlDType;
    use candle_core::{DType, Storage};

    let (num_experts, size_n, size_k) = weights.shape().dims3()?;
    let (input_rows, size_k1) = input.dims2()?;
    assert!(
        size_k == size_k1,
        "input {:?} and weight {:?} last dim mismatch!",
        size_k1,
        size_k,
    );

    let size_m = if topk_weights.is_none() {
        input_rows * topk
    } else {
        input_rows
    };

    let gguf_type: i32 = match weights.dtype() {
        GgmlDType::Q8_0 => 0,
        GgmlDType::Q4K => 1,
        GgmlDType::Q2K => 2,
        GgmlDType::Q3K => 3,
        GgmlDType::Q5K => 4,
        GgmlDType::Q6K => 5,
        GgmlDType::IQ2_XXS => 6,
        GgmlDType::IQ2_XS => 7,
        GgmlDType::IQ3_XXS => 8,
        GgmlDType::IQ4_XS => 9,
        GgmlDType::IQ1_S => 10,
        GgmlDType::IQ4_NL => 11,
        GgmlDType::IQ3_S => 12,
        GgmlDType::IQ2_S => 13,
        GgmlDType::IQ1_M => 14,
        t if t.is_extended_gguf() => t.to_u32() as i32,
        _ => {
            candle_core::bail!(
                "moe_gemm_gguf Metal does not support {:?} weights!",
                weights.dtype()
            )
        }
    };

    let block_size_bytes = weights.dtype().type_size() as i32;
    let qk = weights.dtype().block_size() as i32;
    if size_k == 0 || size_k % (qk as usize) != 0 {
        candle_core::bail!("invalid packed GGUF expert width {size_k}");
    }

    let compute_dtype = if dtype == DType::F16 || dtype == DType::BF16 {
        dtype
    } else {
        DType::F16
    };

    let input_cast = if input.dtype() != compute_dtype {
        input.to_dtype(compute_dtype)?
    } else {
        input.clone()
    };

    let dev = input.device();
    // Allocate before fetching the command buffer: `Tensor::zeros` is itself a
    // Metal op and can make candle commit the current buffer and open a new
    // one, after which encoding into the old handle aborts with
    // "_status < MTLCommandBufferStatusCommitted".
    let output = Tensor::zeros((size_m, size_n), DType::F32, dev)?;

    let metal_dev = dev.as_metal_device()?;
    {
        let (input_s, input_l) = input_cast.storage_and_layout();
        let input_s = match &*input_s {
            Storage::Metal(s) => s,
            _ => candle_core::bail!("input must be a metal tensor"),
        };

        let weights_buf = weights.metal_buffer()?;

        let (sti_s, sti_l) = sorted_token_ids.storage_and_layout();
        let sti_s = match &*sti_s {
            Storage::Metal(s) => s,
            _ => candle_core::bail!("sorted_token_ids must be a metal tensor"),
        };

        let (eid_s, eid_l) = experts_ids.storage_and_layout();
        let eid_s = match &*eid_s {
            Storage::Metal(s) => s,
            _ => candle_core::bail!("experts_ids must be a metal tensor"),
        };

        let topk_weights_buf = if let Some(tw) = topk_weights {
            let (tw_s, tw_l) = tw.storage_and_layout();
            let tw_s = match &*tw_s {
                Storage::Metal(s) => s,
                _ => candle_core::bail!("topk_weights must be a metal tensor"),
            };
            Some((
                tw_s.buffer().clone(),
                tw_l.start_offset() * tw.dtype().size_in_bytes(),
            ))
        } else {
            None
        };

        let (output_s, output_l) = output.storage_and_layout();
        let output_s = match &*output_s {
            Storage::Metal(s) => s,
            _ => candle_core::bail!("output must be a metal tensor"),
        };

        let tw_ref = topk_weights_buf
            .as_ref()
            .map(|(buf, off)| (buf as &metal::Buffer, *off));

        let encoder = metal_dev.command_encoder()?;
        metal_kernels::call_moe_gguf_gemm(
            metal_dev.device(),
            encoder.as_ref(),
            metal_kernels::Kernels::default(),
            compute_dtype,
            input_s.buffer(),
            input_l.start_offset() * compute_dtype.size_in_bytes(),
            weights_buf,
            0,
            sti_s.buffer(),
            sti_l.start_offset() * sorted_token_ids.dtype().size_in_bytes(),
            eid_s.buffer(),
            eid_l.start_offset() * experts_ids.dtype().size_in_bytes(),
            tw_ref,
            output_s.buffer(),
            output_l.start_offset() * DType::F32.size_in_bytes(),
            num_experts as i32,
            topk as i32,
            size_m as i32,
            size_n as i32,
            size_k as i32,
            is_prefill,
            gguf_type,
            block_size_bytes,
            qk,
        )
        .map_err(candle_core::Error::wrap)?;
    }

    Ok(output)
}

#[cfg(not(any(feature = "cuda", feature = "metal")))]
pub fn moe_gemm_gguf(
    _: &Tensor,
    _: &QTensor,
    _: &Option<Tensor>,
    _: &Tensor,
    _: &Tensor,
    _: usize,
    _: bool,
    _: candle_core::DType,
) -> Result<Tensor> {
    candle_core::bail!("moe_gemm_gguf is not implemented on this platform!")
}

#[cfg(test)]
mod tests {
    use super::{build_routed_rows_metadata, RoutedRowsMetadata};

    #[cfg(feature = "cuda")]
    #[test]
    fn gguf_single_token_routing_is_order_independent() -> candle_core::Result<()> {
        use candle_core::quantized::{GgmlDType, QTensor};
        use candle_core::{DType, Device, Tensor};

        let dev = Device::new_cuda(0)?;
        let experts = Tensor::from_slice(&[3u32, 7, 1, 0, 4, 6, 5, 2], (1, 8), &dev)?;
        let slots = Tensor::arange(0u32, 8, &dev)?;
        let (sorted, perm) = experts.flatten_all()?.sort_last_dim(true)?;
        for (down, ty) in [(false, GgmlDType::Q4K), (true, GgmlDType::Q5K)] {
            let w = Tensor::rand(-0.1f32, 0.1, (8, 64, 512), &dev)?;
            let w = QTensor::quantize_on_device(&w, ty, &dev)?;
            let x = Tensor::rand(-1f32, 1., (if down { 8 } else { 1 }, 512), &dev)?;
            let scales = down
                .then(|| Tensor::rand(0.05f32, 0.7, (1, 8), &dev))
                .transpose()?;
            let run = |ids, indices| {
                super::moe_gemm_gguf(&x, &w, &scales, indices, ids, 8, false, DType::BF16)
            };
            let delta = (run(&experts, &slots)? - run(&sorted, &perm)?)?;
            assert_eq!(delta.abs()?.max_all()?.to_scalar::<f32>()?, 0.);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gguf_indexed_prefill_crosses_grid_y_limit() -> candle_core::Result<()> {
        use candle_core::quantized::{ggml_file::qtensor_from_ggml, GgmlDType};
        use candle_core::{DType, Device, Tensor};

        let dev = Device::new_cuda(0)?;
        let (rows, n, k) = (65536, 4, 256);
        // IQ4_NL uses indexed GEMV even for prefill. Nibble 8 maps to +1.
        let mut block = [0x88; 18];
        block[..2].copy_from_slice(&half::f16::ONE.to_le_bytes());
        let weights = qtensor_from_ggml(
            GgmlDType::IQ4_NL,
            &block.repeat(n * k / 32),
            vec![1, n, k],
            &dev,
        )?;
        let x = Tensor::ones((rows, k), DType::F32, &dev)?;
        let sorted = Tensor::arange(0u32, rows as u32, &dev)?;
        let experts = Tensor::zeros(rows, DType::U32, &dev)?;
        let out =
            super::moe_gemm_gguf(&x, &weights, &None, &sorted, &experts, 1, true, DType::F16)?;
        // Check every row, including the second grid slice and quantization window.
        let error = (out - k as f64)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(error < 0.25, "maximum error {error}");
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gguf_prefill_swiglu_matches_unfused() -> candle_core::Result<()> {
        use candle_core::{DType, Device, Module, Tensor};
        let dev = Device::new_cuda(0)?;
        if crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
            return Ok(());
        }
        let gate = Tensor::randn(0f32, 1., (6, 513), &dev)?.narrow(0, 1, 5)?;
        let up = Tensor::randn(0f32, 1., (5, 513), &dev)?;
        let actual = super::gguf_prefill_swiglu(&gate, &up)?;
        let expected =
            (candle_nn::Activation::Silu.forward(&gate)? * &up)?.to_dtype(DType::BF16)?;
        let diff = (actual - expected)?
            .to_dtype(DType::F32)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        assert_eq!(diff, 0.);
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn gguf_grouped_prefill_matches_indexed_across_tiles() -> candle_core::Result<()> {
        use candle_core::quantized::{GgmlDType, QTensor};
        use candle_core::{DType, Device, Tensor};

        let dev = Device::new_cuda(0)?;
        let sm = crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0);
        let (tokens, topk, experts) = (137usize, 2usize, 4usize);
        let count = tokens * topk;
        // Skewed segments cross the 32-row boundary, with one empty expert.
        let mut ids: Vec<_> = (0..count as u32).collect();
        let expert = |i: u32| {
            if i % 2 == 0 {
                0u32
            } else if i % 7 == 0 {
                2
            } else {
                3
            }
        };
        ids.sort_by_key(|&i| expert(i));
        let expert_ids = Tensor::from_vec(ids.iter().map(|&i| expert(i)).collect(), count, &dev)?;
        let sorted = Tensor::from_vec(ids, count, &dev)?;
        for ty in [GgmlDType::Q4K, GgmlDType::Q5K, GgmlDType::Q6K] {
            let rows = Tensor::arange(0u32, count as u32, &dev)?;
            let routes = Tensor::from_vec((0..count as u32).map(expert).collect(), count, &dev)?;
            for (down, n) in [
                (false, 64),
                (true, 64),
                (true, 48),
                (false, 128),
                (true, 128),
            ] {
                let k = if down { 512 } else { 2048 };
                let w = Tensor::rand(-0.1f32, 0.1, (experts, n, k), &dev)?;
                let w = QTensor::quantize_on_device(&w, ty, &dev)?;
                let x = Tensor::rand(-1f32, 1., (if down { count } else { tokens }, k), &dev)?;
                let scales = down
                    .then(|| Tensor::rand(0.05f32, 0.7, (tokens, topk), &dev))
                    .transpose()?;
                for dtype in [DType::F16, DType::BF16] {
                    if sm < 80 && dtype == DType::BF16 {
                        continue;
                    }
                    let run = |prefill| {
                        super::moe_gemm_gguf(
                            &x,
                            &w,
                            &scales,
                            &sorted,
                            &expert_ids,
                            topk,
                            prefill,
                            dtype,
                        )
                    };
                    let reference = run(false)?;
                    let direct =
                        super::moe_gemm_gguf(&x, &w, &scales, &rows, &routes, topk, false, dtype)?;
                    let delta = (direct - &reference)?
                        .abs()?
                        .max_all()?
                        .to_scalar::<f32>()?;
                    assert_eq!(delta, 0., "{ty:?} {dtype:?} down={down} n={n}");
                    let out = run(true)?;
                    let diff = (&out - &reference)?.sqr()?.sum_all()?.to_scalar::<f32>()?;
                    let norm = reference.sqr()?.sum_all()?.to_scalar::<f32>()?;
                    let err = (diff / norm).sqrt();
                    // Indexed GEMV quantizes activations to Q8_1. WMMA uses F16/BF16.
                    assert!(
                        err < 0.01,
                        "{ty:?} {dtype:?} down={down} relative RMS {err}"
                    );
                    for _ in 0..3 {
                        let delta = (run(true)? - &out)?.abs()?.max_all()?.to_scalar::<f32>()?;
                        assert_eq!(delta, 0., "{ty:?} {dtype:?} down={down}");
                    }
                }
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", not(feature = "cutlass")))]
    #[test]
    fn fp8_prefill_matches_generic_wmma_for_partial_segments() -> candle_core::Result<()> {
        use candle_core::{DType, Device, Tensor};

        let dev = Device::new_cuda(0)?;
        let sm = crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0);
        let (tokens, n, k) = (137usize, 192usize, 256usize);
        let rows = tokens * 2;
        let ids = (0..rows as u32)
            .step_by(2)
            .chain((1..rows as u32).step_by(2));
        let sorted = Tensor::from_vec(ids.collect(), rows, &dev)?;
        let experts =
            Tensor::from_vec((0..rows).map(|i| (i / tokens) as u32).collect(), rows, &dev)?;
        let w = Tensor::from_vec(
            (0..2 * n * k).map(|i| (i % 120) as u8).collect(),
            (2, n, k),
            &dev,
        )?;
        let scales = Tensor::rand(0.01f32, 0.05, (2, 2, 2), &dev)?;
        // Duplicating each K scale gives the same weights at a 64-column
        // block size, which exercises the generic WMMA implementation.
        let small = Tensor::stack(&[&scales, &scales], 3)?.flatten_from(2)?;
        for down in [false, true] {
            let x = Tensor::rand(-1f32, 1., (if down { rows } else { tokens }, k), &dev)?;
            let routing = down
                .then(|| Tensor::rand(0.1f32, 0.8, (tokens, 2), &dev))
                .transpose()?;
            for dtype in [DType::F16, DType::BF16] {
                if sm < 80 && dtype == DType::BF16 {
                    continue;
                }
                let x = x.to_dtype(dtype)?;
                let run = |sc, block| {
                    super::moe_gemm_fp8(
                        &x, &w, sc, &routing, &sorted, &experts, 2, 128, block, true,
                    )
                };
                let diff = (run(&scales, 128)? - run(&small, 64)?)?.to_dtype(DType::F32)?;
                assert_eq!(
                    diff.abs()?.max_all()?.to_scalar::<f32>()?,
                    0.,
                    "{dtype:?} down={down}"
                );
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "cuda", not(feature = "cutlass")))]
    #[test]
    fn fp8_decode_matches_generic_gemv() -> candle_core::Result<()> {
        use candle_core::{DType, Device, Tensor};

        let dev = Device::new_cuda(0)?;
        let sm = crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0);
        let sorted = Tensor::new(&[2u32, 4, 0, 6, 3, 5, 1, 7], &dev)?;
        let experts = Tensor::new(&[0u32, 0, 0, 0, 1, 1, 1, 1], &dev)?;
        let n = 256;
        for (k, down) in [(2048, false), (512, true)] {
            let w = Tensor::from_vec(
                (0..2 * n * k)
                    .map(|i| ((i * 37) % 255) as u8)
                    .map(|v| if v == 127 { 0 } else { v })
                    .collect(),
                (2, n, k),
                &dev,
            )?;
            let scales = Tensor::rand(0.001f32, 0.02, (2, n / 128, k / 128), &dev)?;
            let small = Tensor::stack(&[&scales, &scales], 3)?.flatten_from(2)?;
            let routing = down
                .then(|| Tensor::rand(0.01f32, 0.8, (4, 2), &dev))
                .transpose()?;
            for dtype in [DType::F16, DType::BF16] {
                if dtype == DType::BF16 && sm < 80 {
                    continue;
                }
                let x = Tensor::rand(-1f32, 1., (if down { 8 } else { 4 }, k), &dev)?
                    .to_dtype(dtype)?;
                let run = |sc, block| {
                    super::moe_gemm_fp8(
                        &x, &w, sc, &routing, &sorted, &experts, 2, 128, block, false,
                    )
                };
                let diff = (run(&scales, 128)? - run(&small, 64)?)?.to_dtype(DType::F32)?;
                assert_eq!(
                    diff.abs()?.max_all()?.to_scalar::<f32>()?,
                    0.,
                    "{dtype:?} k={k}"
                );
            }
        }
        Ok(())
    }

    fn assert_metadata_eq(actual: RoutedRowsMetadata, expected: RoutedRowsMetadata) {
        assert_eq!(actual.sorted_token_ids, expected.sorted_token_ids);
        assert_eq!(actual.scatter_ids, expected.scatter_ids);
        assert_eq!(actual.expert_offsets, expected.expert_offsets);
        assert_eq!(actual.expert_counts, expected.expert_counts);
        assert_eq!(actual.sf_offsets, expected.sf_offsets);
        assert_eq!(actual.problem_sizes, expected.problem_sizes);
        assert_eq!(actual.total_sf_rows, expected.total_sf_rows);
        assert_eq!(actual.total_expanded, expected.total_expanded);
    }

    #[test]
    fn routed_rows_metadata_for_gate_up_input_uses_token_rows() {
        let actual =
            build_routed_rows_metadata(&[vec![2, 0], vec![1, 2]], 3, 64, 32, false).unwrap();
        let expected = RoutedRowsMetadata {
            sorted_token_ids: vec![0, 1, 0, 1],
            scatter_ids: vec![1, 2, 0, 3],
            expert_offsets: vec![0, 1, 2],
            expert_counts: vec![1, 1, 2],
            sf_offsets: vec![0, 128, 256],
            problem_sizes: vec![1, 64, 32, 1, 64, 32, 2, 64, 32],
            total_sf_rows: 384,
            total_expanded: 4,
        };
        assert_metadata_eq(actual, expected);
    }

    #[test]
    fn routed_rows_metadata_for_down_proj_input_uses_routed_rows() {
        let actual =
            build_routed_rows_metadata(&[vec![2, 0], vec![1, 2]], 3, 64, 32, true).unwrap();
        let expected = RoutedRowsMetadata {
            sorted_token_ids: vec![1, 2, 0, 3],
            scatter_ids: vec![1, 2, 0, 3],
            expert_offsets: vec![0, 1, 2],
            expert_counts: vec![1, 1, 2],
            sf_offsets: vec![0, 128, 256],
            problem_sizes: vec![1, 64, 32, 1, 64, 32, 2, 64, 32],
            total_sf_rows: 384,
            total_expanded: 4,
        };
        assert_metadata_eq(actual, expected);
    }
}

/// Moet-style 2-bit MoE GEMM: unpack W2 planes → e4m3 + F32 scales, then `moe_gemm_fp8`.
/// Scale blocks are `(1, 32)` matching UE8M0 block-K.
///
/// Decode / small batches (`size_m < E`): unpack **only** the experts listed in
/// `experts_ids` (on-the-fly dequant, Moet-style activation path), remap ids to
/// local `[0..U)`, then FP8 GEMM. Prefill with large M falls back to full unpack.
#[cfg(feature = "cuda")]
pub fn moe_gemm_w2(
    input: &Tensor,
    planes: &Tensor,
    scale_planes: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    n: usize,
    k: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    let input = if input.dtype() == candle_core::DType::BF16 {
        input.clone()
    } else {
        input.to_dtype(candle_core::DType::BF16)?
    };
    let input = crate::moe_w2::moe_w2_quantize_dequantize_activation(&input)?;
    let e = planes.dim(0)?;
    let size_m = experts_ids.elem_count();

    // Prefill (eager): host-side bounds check. Decode runs under CUDA graph
    // capture — `to_vec1` is a D2H sync that invalidates stream capture.
    if is_prefill {
        let route_ids = experts_ids
            .to_dtype(candle_core::DType::U32)?
            .contiguous()?
            .flatten_all()?
            .to_vec1::<u32>()?;
        for &expert in &route_ids {
            if expert as usize >= e {
                candle_core::bail!(
                    "moe_gemm_w2: routed expert id {} is outside the {}-expert table",
                    expert,
                    e
                );
            }
        }
    }

    // Decode: unpack one weight row per route assignment (duplicates allowed)
    // and remap to local `[0..size_m)` with a device arange — no D2H/H2D.
    // Prefill with large M uses full unpack. Host-side unique compaction used
    // to D2H+H2D every decode step and broke CUDA graph capture.
    let force_full = std::env::var("XINFER_W2_FULL_UNPACK").is_ok();
    let (weights_u8, scales_f32, compact_route_ids) =
        if !force_full && !is_prefill && size_m > 0 && size_m < e {
            let route_ids_tensor = experts_ids
                .to_dtype(candle_core::DType::U32)?
                .contiguous()?;
            let (w, s) = crate::moe_w2::moe_w2_unpack_by_ids_to_fp8(
                planes,
                scale_planes,
                &route_ids_tensor,
                n,
                k,
            )?;
            let compact = Tensor::arange(0u32, size_m as u32, experts_ids.device())?
                .reshape(experts_ids.dims())?;
            (w, s, compact)
        } else {
            let (w, s) = crate::moe_w2::moe_w2_unpack_to_fp8(planes, scale_planes, n, k)?;
            (w, s, experts_ids.clone())
        };

    // W2 uses block_size_n=1 / block_size_k=32 scales. The decode FP8 GEMV
    // path has been observed to illegal-address with that layout on Hopper;
    // prefill WMMA with the same scales is stable. Always take WMMA for W2.
    moe_gemm_fp8(
        &input,
        &weights_u8,
        &scales_f32,
        topk_weights,
        sorted_token_ids,
        &compact_route_ids,
        topk,
        1,
        32,
        true,
    )
}

#[cfg(not(feature = "cuda"))]
pub fn moe_gemm_w2(
    input: &Tensor,
    planes: &Tensor,
    scale_planes: &Tensor,
    topk_weights: &Option<Tensor>,
    sorted_token_ids: &Tensor,
    experts_ids: &Tensor,
    topk: usize,
    n: usize,
    k: usize,
    is_prefill: bool,
) -> Result<Tensor> {
    let _ = (
        input,
        planes,
        scale_planes,
        topk_weights,
        sorted_token_ids,
        experts_ids,
        topk,
        n,
        k,
        is_prefill,
    );
    candle_core::bail!("moe_gemm_w2 requires cuda feature")
}

#[cfg(all(test, feature = "cuda"))]
#[test]
fn grouped_mxfp4_matches_indexed_with_partial_tiles() -> candle_core::Result<()> {
    use candle_core::IndexOp;
    use candle_core::{DType, Device, Tensor};
    let dev = Device::new_cuda(0)?;
    if crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 80 {
        return Ok(());
    }
    let (m, k, n, e) = (71, 96, 72, 3);
    let ids = Tensor::from_vec([0u32, 2].repeat(m), (m, 2), &dev)?;
    let w = Tensor::from_vec(
        (0..e * n * k / 2).map(|i| (i * 11) as u8).collect(),
        (e, n, k / 2),
        &dev,
    )?;
    let scales = Tensor::from_vec(
        (0..e * n * k / 32).map(|i| 124 + (i % 4) as u8).collect(),
        (e, n, k / 32),
        &dev,
    )?;
    // Powers of two commute with the indexed path’s earlier output rounding.
    let routes = Tensor::from_vec([0.25f32, 0.5].repeat(m), (m, 2), &dev)?;
    for dtype in [DType::BF16, DType::F16] {
        let bias = Tensor::ones((e, n), dtype, &dev)?;
        for routed in [true, false] {
            let x = Tensor::from_vec(
                (0..m * 2 * k).map(|i| (i % 7) as f32 - 3.).collect(),
                (m, 2, k),
                &dev,
            )?
            .to_dtype(dtype)?;
            let x = if routed {
                x
            } else {
                x.i((.., 0, ..))?.contiguous()?
            };
            let run = |prefill| {
                moe_gemm_mxfp4(
                    &x,
                    &w,
                    &scales,
                    routed.then_some(&bias),
                    &ids,
                    prefill,
                    Some(&routes),
                )?
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()
            };
            assert_eq!(run(true)?, run(false)?);
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "cuda", feature = "cutlass"))]
#[test]
fn fp8_routed_decode_matches_grouped_prefill() -> Result<()> {
    use candle_core::{DType, Device};
    let dev = Device::new_cuda(0)?;
    if crate::cuda_utils::sm_version(dev.as_cuda_device()?).unwrap_or(0) < 90 {
        return Ok(());
    }
    // Exercise an empty expert, repeated routes, and both token and
    // pre-expanded inputs. All values are exactly representable in E4M3.
    let weights = Tensor::from_vec(vec![0x38u8; 3 * 256 * 512], (3, 256, 512), &dev)?;
    let scales = Tensor::from_vec(
        [vec![1f32; 8], vec![2.; 8], vec![0.5; 8]].concat(),
        (3, 2, 4),
        &dev,
    )?;
    let ids = Tensor::new(&[2u32, 0, 0, 2, 2, 0], &dev)?;
    let rows = Tensor::arange(0u32, 6, &dev)?;
    let sorted_ids = Tensor::new(&[0u32, 0, 0, 2, 2, 2], &dev)?;
    let sorted_rows = Tensor::new(&[1u32, 2, 5, 0, 3, 4], &dev)?;
    for routed in [false, true] {
        let n = if routed { 6 } else { 3 };
        let input = Tensor::arange(1u32, n + 1, &dev)?
            .to_dtype(DType::BF16)?
            .unsqueeze(1)?
            .repeat((1, 512))?;
        let routing = routed
            .then(|| Tensor::new(&[0.25f32, 0.75, 0.5, 0.5, 0.75, 0.25], &dev))
            .transpose()?;
        let run = |tokens, experts, prefill| {
            moe_gemm_fp8(
                &input, &weights, &scales, &routing, tokens, experts, 2, 128, 128, prefill,
            )
        };
        let grouped = run(&sorted_rows, &sorted_ids, true)?;
        let direct = run(&rows, &ids, false)?;
        let err = (grouped - direct)?.abs()?.to_dtype(DType::F32)?;
        assert_eq!(err.max_all()?.to_scalar::<f32>()?, 0.);
    }
    Ok(())
}
