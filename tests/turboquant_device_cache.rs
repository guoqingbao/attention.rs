//! The TurboQuant global cache is keyed by device ordinal: initializing the
//! cache for one device must not replace another device's entry.

use attention_rs::{
    get_turboquant_block_size, get_turboquant_mode, init_turboquant_cache, with_turboquant_layer,
    TurboquantLayerCache, TurboquantMode,
};
use candle_core::{DType, Device, Result, Tensor};

fn layers(n: usize) -> Result<Vec<TurboquantLayerCache>> {
    (0..n)
        .map(|_| {
            Ok(TurboquantLayerCache {
                k_absmax: None,
                k_quant: None,
                v_absmax: Tensor::zeros(1, DType::F32, &Device::Cpu)?,
                v_quant: Tensor::zeros(1, DType::U8, &Device::Cpu)?,
            })
        })
        .collect()
}

#[test]
fn init_for_one_device_keeps_the_other() -> Result<()> {
    init_turboquant_cache(100, TurboquantMode::Turbo4, layers(2)?, 32);
    init_turboquant_cache(101, TurboquantMode::Turbo3, layers(3)?, 64);

    assert_eq!(get_turboquant_mode(100), Some(TurboquantMode::Turbo4));
    assert_eq!(get_turboquant_mode(101), Some(TurboquantMode::Turbo3));
    assert_eq!(get_turboquant_block_size(100), 32);
    assert_eq!(get_turboquant_block_size(101), 64);
    assert!(with_turboquant_layer(100, 2, |_, _| ()).is_none());
    assert!(with_turboquant_layer(101, 2, |_, _| ()).is_some());
    assert_eq!(get_turboquant_mode(102), None);

    // Re-initializing one device replaces only that device's entry.
    init_turboquant_cache(100, TurboquantMode::Turbo8, layers(1)?, 16);
    assert_eq!(get_turboquant_mode(100), Some(TurboquantMode::Turbo8));
    assert_eq!(get_turboquant_mode(101), Some(TurboquantMode::Turbo3));
    Ok(())
}
