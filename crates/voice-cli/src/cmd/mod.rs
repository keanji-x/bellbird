//! Subcommand modules for `voice-cli`.

use std::time::Instant;

use voice_contract::{TtsError, AUDIO_BYTES_PER_SAMPLE};
use voice_models::PcmStream;

mod basic;
mod bench_vox2;
mod stream_sim;
mod stress;
mod synth;

pub(crate) use basic::{run_inspect_qtts, run_probe_device, run_smoke};
pub(crate) use bench_vox2::run_bench_vox2_batch;
pub(crate) use stream_sim::run_stream_sim;
pub(crate) use stress::run_stress;
pub(crate) use synth::run_synth;

pub(super) const STRESS_NOVEL_PARAGRAPHS: &[&str] = &[
    "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。他停下脚步，抬头望向黑沉沉的屋檐，听见瓦片上细密的雨声。片刻后，一阵急促的马蹄声从巷口由远及近传来，打破了整条街的死寂。来人勒住缰绳，翻身下马，手中紧握着一封沾满泥水的密信。灯火映照在他疲惫却坚定的脸上，仿佛一场席卷全城的风暴即将拉开序幕。",
    "茶楼二层的木窗微微颤动，窗外雨丝斜织成一片灰白的幕布。老掌柜端起粗瓷茶碗，轻轻吹散浮在水面的热气，目光却始终没有离开楼下的石板路。三个身披蓑衣的身影在牌坊下短暂停留，低声交谈了几句，便各自隐入不同的暗巷。屋内的铜漏滴答作响，每一声都像是敲在众人心头的警钟。谁都明白，天亮之前，这座古城恐怕再难恢复往日的宁静。",
    "书房里只点着一盏油灯，跳动的火苗将书架的影子拉得很长。少年展开泛黄的舆图，指尖沿着江岸的虚线缓缓移动，最终停在渡口旁的一处标记上。那里的水势一向湍急，寻常商船夜里绝不敢靠岸，却恰恰是最容易避开耳目的通道。窗外忽然传来三声轻叩，节奏不急不缓，正是约定的暗号。他迅速收起舆图，吹熄油灯，转身推开了通往后院的侧门。",
];

pub(super) fn parse_optional_u64_flag(args: &[String], flag: &str) -> Result<Option<u64>, String> {
    let Some(pos) = args.iter().position(|a| a == flag) else {
        return Ok(None);
    };
    let Some(raw) = args.get(pos + 1) else {
        return Err(format!("Missing value for {flag}"));
    };
    raw.parse::<u64>()
        .map(Some)
        .map_err(|_| format!("Invalid {flag} value `{raw}` (expected unsigned integer)"))
}

pub(super) fn read_stream_to_f32(
    stream: &mut dyn PcmStream,
    sample_rate: u32,
    t_req: Instant,
) -> Result<(Vec<f32>, Option<f64>), TtsError> {
    let mut buf = vec![0u8; sample_rate.max(1) as usize / 5 * AUDIO_BYTES_PER_SAMPLE];
    let mut pcm_f32: Vec<f32> = Vec::new();
    let mut ttfa_ms: Option<f64> = None;
    while let Some(meta) = stream.read_pcm_into(&mut buf)? {
        let n = meta.bytes_written as usize;
        if n > 0 {
            if ttfa_ms.is_none() {
                ttfa_ms = Some(t_req.elapsed().as_secs_f64() * 1000.0);
            }
            for &pair in buf[..n].as_chunks::<2>().0 {
                pcm_f32.push(i16::from_le_bytes(pair) as f32 / 32768.0);
            }
        }
        if meta.is_final {
            break;
        }
    }
    Ok((pcm_f32, ttfa_ms))
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_contract::ChunkMeta;
    use voice_engine::OutputMode;

    struct FailingStream;
    impl PcmStream for FailingStream {
        fn read_pcm_into(&mut self, _out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
            Err(TtsError::Cancelled)
        }
    }

    #[test]
    fn shared_voice_service_tts_registrations_resolve_voxcpm_and_ming() {
        for mode in [OutputMode::Contract, OutputMode::Native] {
            let regs = voice_engine::tts_registrations(mode);
            for arch in ["voxcpm2", "ming_dense"] {
                let matches = regs
                    .iter()
                    .filter(|entry| entry.factory().supports_arch(arch))
                    .count();
                assert_eq!(matches, 1, "expected exactly 1 registration for {arch}");
            }
            for rejected in [
                "",
                "voxcpm15",
                "voxcpm1.5",
                "voxcpm-1.5",
                "qwen3_tts",
                "unknown_arch",
                "mock",
            ] {
                assert!(
                    regs.iter().all(|entry| !entry.factory().supports_arch(rejected)),
                    "unexpected registration match for {rejected}"
                );
            }
        }
    }

    #[test]
    fn read_stream_and_seed_parser_return_errors_without_panicking() {
        let mut s = FailingStream;
        assert_eq!(
            read_stream_to_f32(&mut s, 24_000, Instant::now()).unwrap_err(),
            TtsError::Cancelled
        );
        let args = |xs: &[&str]| xs.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>();
        assert_eq!(parse_optional_u64_flag(&args(&[]), "--seed"), Ok(None));
        assert_eq!(
            parse_optional_u64_flag(&args(&["--seed", "123"]), "--seed"),
            Ok(Some(123))
        );
        assert!(parse_optional_u64_flag(&args(&["--seed"]), "--seed").is_err());
        assert!(parse_optional_u64_flag(&args(&["--seed", "abc"]), "--seed").is_err());
    }
}
