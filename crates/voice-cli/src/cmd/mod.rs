//! Subcommand modules for `voice-cli`.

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
