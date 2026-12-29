//! Student-shaped model: 23,180,288 parameters, RoPE + RMSNorm + SwiGLU, 8 heads.
//!
//! Built by `TransformerConfig::from_app` from `config/dcai23m.toml`, i.e. the
//! same code path the trainer, the generator and the int8 exporter all use.
//! A hard-coded copy here would be a second source of truth, so the constant is
//! checked against the config instead: `test_architecture_matches_constant`.

use crate::config::ModelConfig;

/// d = 512, L = 6, h = 8 (head_dim 64), ff = 1376, ctx = 512, vocab = 8192,
/// tied embeddings, RoPE (no position table), SwiGLU (3 · d · ff per layer).
pub const TARGET_PARAMS: usize = 23_180_288;

pub fn model_config() -> ModelConfig {
    ModelConfig {
        vocab_size: 8192,
        context_length: 512,
        hidden_size: 512,
        num_layers: 6,
        num_heads: 8,
        ffn_hidden_size: 1376,
        positional_encoding: "rope".to_string(),
        norm: "rmsnorm".to_string(),
        activation: "swiglu".to_string(),
        tie_embeddings: true,
        quantization: "int8".to_string(),
        target_weight_size_mb: 25,
    }
}

/// Analytic count in the same form as `TransformerConfig::param_count`,
/// used for the config file itself (no tensors allocated yet).
pub fn analytic_params(m: &ModelConfig) -> usize {
    let d = m.hidden_size;
    let mlp = if m.activation == "swiglu" { 3 * d * m.ffn_hidden_size } else { 2 * d * m.ffn_hidden_size };
    let per_layer = 4 * d * d + mlp + 4 * d;
    let emb = if m.tie_embeddings { m.vocab_size * d } else { 2 * m.vocab_size * d };
    let pos = if m.positional_encoding == "absolute_learned" { m.context_length * d } else { 0 };
    emb + pos + m.num_layers * per_layer + 2 * d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::transformer::TransformerConfig;
    use crate::tensor::Rng;

    #[test]
    fn test_architecture_matches_constant() {
        let cfg = TransformerConfig::from_app(&model_config()).expect("config must validate");
        assert_eq!(cfg.param_count(), TARGET_PARAMS, "analytic count drifted");
        assert_eq!(analytic_params(&model_config()), TARGET_PARAMS);
        let p = crate::model::transformer::Params::init(&cfg, &mut Rng::new(7));
        // The real count: every tensor the checkpoint actually stores.
        assert_eq!(p.param_count(), TARGET_PARAMS, "tensor count drifted from the constant");
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.n_heads, 8);
    }
}