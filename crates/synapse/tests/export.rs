use std::io::{Cursor, Read};
use synapse::{
    Tensor,
    export::write_neuron,
    nn::{Gpt, GptConfig, Module},
};

fn model(tie_embeddings: bool, vocab_size: usize) -> Gpt {
    Gpt::new(
        GptConfig {
            vocab_size,
            context_length: 5,
            d_model: 6,
            heads: 2,
            layers: 2,
            mlp_ratio: 3,
            tie_embeddings,
        },
        21,
    )
    .unwrap()
}

#[test]
fn gguf_header_offsets_and_payloads_match_the_model() {
    for tie_embeddings in [false, true] {
        let mut model = model(tie_embeddings, 256);
        let position = model
            .named_parameters_mut()
            .into_iter()
            .find(|(name, _)| name == "position_embedding.weight")
            .unwrap()
            .1;
        let values: Vec<_> = (0..30).map(|i| i as f32).collect();
        let strided = Tensor::from_vec(&[6, 5], values)
            .unwrap()
            .transpose(0, 1)
            .unwrap();
        let expected_positions = strided.to_vec();
        position.replace(strided).unwrap();

        let mut gguf = Vec::new();
        write_neuron(&model, &mut gguf).unwrap();
        let mut reader = Cursor::new(gguf.as_slice());
        assert_eq!(&bytes::<4>(&mut reader), b"GGUF");
        assert_eq!(u32::from_le_bytes(bytes(&mut reader)), 3);
        let tensor_count = u64::from_le_bytes(bytes(&mut reader));
        let metadata_count = u64::from_le_bytes(bytes(&mut reader));
        assert_eq!(tensor_count, if tie_embeddings { 36 } else { 37 });
        assert_eq!(metadata_count, 11);
        for _ in 0..metadata_count {
            let name = string(&mut reader);
            match u32::from_le_bytes(bytes(&mut reader)) {
                4 => {
                    let value = u32::from_le_bytes(bytes(&mut reader));
                    match name.as_str() {
                        "general.alignment" => assert_eq!(value, 32),
                        "synapse.version" => assert_eq!(value, 1),
                        "synapse.context_length" => assert_eq!(value, 5),
                        "synapse.embedding_length" => assert_eq!(value, 6),
                        "synapse.feed_forward_length" => assert_eq!(value, 18),
                        "synapse.block_count" | "synapse.attention.head_count" => {
                            assert_eq!(value, 2)
                        }
                        _ => panic!("unexpected integer metadata {name}"),
                    }
                }
                6 => {
                    assert_eq!(name, "synapse.attention.layer_norm_epsilon");
                    assert_eq!(f32::from_le_bytes(bytes(&mut reader)), 1e-5);
                }
                8 => match name.as_str() {
                    "general.architecture" => assert_eq!(string(&mut reader), "synapse"),
                    "tokenizer.ggml.model" => assert_eq!(string(&mut reader), "synapse-byte"),
                    _ => panic!("unexpected string metadata {name}"),
                },
                9 => {
                    assert_eq!(name, "tokenizer.ggml.tokens");
                    assert_eq!(u32::from_le_bytes(bytes(&mut reader)), 8);
                    assert_eq!(u64::from_le_bytes(bytes(&mut reader)), 256);
                    for token in 0..=u8::MAX {
                        assert_eq!(string(&mut reader), format!("<0x{token:02X}>"));
                    }
                }
                kind => panic!("unexpected metadata type {kind}"),
            }
        }

        let mut found_positions = false;
        let mut found_output = false;
        let mut data_len = 0;
        let mut positions_offset = 0;
        for _ in 0..tensor_count {
            let name = string(&mut reader);
            let rank = u32::from_le_bytes(bytes(&mut reader));
            let dimensions: Vec<_> = (0..rank)
                .map(|_| u64::from_le_bytes(bytes(&mut reader)))
                .collect();
            assert_eq!(u32::from_le_bytes(bytes(&mut reader)), 0);
            let offset = u64::from_le_bytes(bytes(&mut reader));
            assert_eq!(offset, data_len);
            data_len += (dimensions.iter().product::<u64>() * 4).next_multiple_of(32);
            if name == "position_embd.weight" {
                assert_eq!(dimensions, [6, 5]);
                positions_offset = offset;
                found_positions = true;
            }
            found_output |= name == "output.weight";
        }
        assert!(found_positions);
        assert_eq!(found_output, !tie_embeddings);
        let data_start = reader.position().next_multiple_of(32);
        assert_eq!(gguf.len(), (data_start + data_len) as usize);
        reader.set_position(data_start + positions_offset);
        let positions: Vec<_> = (0..30)
            .map(|_| f32::from_le_bytes(bytes(&mut reader)))
            .collect();
        assert_eq!(positions, expected_positions);
    }
}

fn bytes<const N: usize>(reader: &mut impl Read) -> [u8; N] {
    let mut bytes = [0; N];
    reader.read_exact(&mut bytes).unwrap();
    bytes
}

fn string(reader: &mut impl Read) -> String {
    let len = u64::from_le_bytes(bytes(reader));
    let mut bytes = vec![0; len as usize];
    reader.read_exact(&mut bytes).unwrap();
    String::from_utf8(bytes).unwrap()
}
