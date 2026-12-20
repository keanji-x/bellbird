# VoxCPM2 量化配方

[小米 15 ModelPack v3](voxcpm2-v3.toml) 是首个历史基线。它固定 v79、KV 512、B1/B4、单路 16 token 预填充和 Q8 嵌入。LM 的 Q/K/O、gate、up 使用 INT4，V、down 使用 INT8，Base LM 第 2、27 层的 down 保留浮点。LocDiT 使用 W8，LocEnc 使用 W4，浮点例外见配方。层号从零开始。浮点例外描述导出图，实际执行精度由后端决定。

## 复刻原包

[锁文件](voxcpm2-v3.lock.json) 的最终资产来自已签名 APK。源模型、校准缓存和 ONNX 的摘要来自现存构建目录，属于事后盘点。旧 APK 没有记录完整的导出链，无法证明它可从这些输入重新量化得到相同二进制。请独立存档原始 APK，勿将权重或签名密钥提交到仓库。

从仓库根目录运行。使用 Python 3.11+，打包环境见 [Android 构建说明](../../docs/BUILD_APK.zh-CN.md)。将 APK 指向原始文件。恢复目录必须不存在。

```bash
APK=dist/release/v3-voxcpm2-npu-v79-model-pack/bellbird-model-v3-sd8elite-v79.apk
DIR=target/reference-v3
python3 tools/qnn-locdit-export/model_recipe.py --recipe voxcpm2-v3 \
  --extract-apk "$APK" --out-dir "$DIR"
args=(--profile voxcpm2-npu-v79 --mode bbpack --recipe voxcpm2-v3
      --version v3 --build-number 3 --release-naming --out-dir target/rebuilt-v3
      --model "$DIR/voxcpm2.qtts" --graph-dir "$DIR"
      --bbpack-signing-key /path/to/ed25519_private.pem)
python3 scripts/build-apk.py "${args[@]}" --doctor --json
# ready 为 true 后执行
python3 scripts/build-apk.py "${args[@]}"
```

也可以用锁定的完整 QTTS 和已编译的单一图目录，打包器会裁剪并验证 slim QTTS。配方模式检查输入与实际暂存的 13 个图文件、5 份共享权重、模型摘要、SDK 和 KV 长度，并将配方和锁写入本地 build-receipt.json。新打包输出使用 Ed25519 签名的 `.bbpack` 归档。该模式用于历史复刻，不能据此宣称新版本通过了音质验证。

## 实验与新版本

当前导出器重放 v3 的 LocEnc 会触发现行数值门槛。实测原始 W4 B1 余弦相似度 0.99443，要求大于 0.995。旧 LM 缓存缺少 KV 长度。请保留旧包，使用[独立候选](candidates/v3-locenc-mixed.toml)重做校准。候选保留 LocEnc 输出与 down 投影的 INT8 保护，继承 v3 的浮点例外。相较旧包还包含 LM 校准流程升级，不能将整体变化只归因于 LocEnc。

使用带 PyTorch、safetensors、ONNX、ORT 和 QNN EP 的导出环境。HF_DIR 应包含 model.safetensors、config.json 和 tokenizer.json，CACHE_DIR 应包含锁定的 _calib_v2_cache.npz。候选输出目录必须尚未创建。

```bash
TOOLS=tools/qnn-locdit-export
python3 "$TOOLS/model_recipe.py" --candidate build/recipes/candidates/v3-locenc-mixed.toml \
  --hf-dir "$HF_DIR" --cache-dir "$CACHE_DIR" --out-dir target/v3-trial-onnx
python3 "$TOOLS/compile_htp_offline.py" --arch v79 --full-npu-b4 \
  --in-dir target/v3-trial-onnx --out-dir target/v3-trial-graphs \
  --model-fp 6e2691e2ae78566b1049c7555a5a1a3a
```

两条命令均支持 --dry-run。第一步成功后才会写出 export-receipt.json。第二步使用当前工具链（QNN 2.53.x，SDK 版本直接从编译产物自动提取，历史 v3 锁保持不变），按回执核对全部输入并把来源写入 htp_manifest.json。B4 解码图由单步图派生，每个 LM 分片共用一份权重，LocDiT 和 LocEnc 各共享一份。prefill_tokens 表示预填充长度，与浮点精度无关。

新编译的产物可能因图名、工具链或编译过程发生变化。保留候选回执和完整产物，完成逐层差异、听感、持续播放欠载与功耗验证后再评审新 ID 和新锁文件。不要重写 v3 锁来消除校验错误。未指定配方的传统 B1 或一体包构建不提供基线一致性保证。更新 Core 无需修改配方。

## 候选打包和回执

只有登记到 candidates/ 的配方才可以按名称打包。编译器在四路模式下要求完整导出回执，检查十份输入的名称与摘要。候选打包检查编译清单对应的后端、SDK、全部图与权重，防止实验目录混用。以下示例只做预检，使用新的测试版本号和单独输出目录，不会更新手机。

```bash
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --mode bbpack \
  --recipe v3-locenc-mixed --graph-dir target/v3-trial-graphs \
  --model "$DIR/voxcpm2.qtts" --version v4 --build-number 4 \
  --bbpack-signing-key /path/to/ed25519_private.pem \
  --out-dir target/v3-trial-pack --doctor --json
```

旧的 v79 ModelPack --full-npu-b4 选项默认选择 voxcpm2-v3。普通 B1 构建不变。摘要防止误混文件；导出与编译回执必须来自可信构建环境，不能用作第三方签名凭证。

## 跨设备规划

设备能力来自 SoC 注册表和已有构建 profile。归档 v3 TOML 中的 profile 仅用于识别原始资产，读取时从量化策略中移除，保留原始配方文件与摘要。相同策略跨架构复用，编译后的权重和计算图必须逐目标验证。

```bash
for arch in v79 v81; do
  for recipe in voxcpm2-v3 v3-locenc-mixed; do
    python3 scripts/build-apk.py --no-local-config --mode bbpack \
      --profile "voxcpm2-npu-$arch" --recipe "$recipe" \
      --version v3 --build-number 3 --release-naming --plan --json
  done
done
```

查看 quantization_plan 里的 policy_sha256、precision、target_arch、soc_model 和 archive。precision 展示导出策略的默认位宽及例外，不能推断设备指令精度。LocEnc 的 expected_float_down 仅校验校准结果。只有原始 v79 与标准 v3 组合使用归档锁。其他组合按候选处理，必须提供匹配的目标架构、SoC 编译编号、SDK、导出回执与产物摘要。切换目标时将编译命令的 --arch 一起切换并使用独立目录。--plan 只验证配置，不代表数值门槛或真机验收通过。

候选默认保存在 dist/candidates 下，按 profile、版本、配方 ID、策略摘要和构建号隔离。显式 --out-dir 也会追加这些子目录。APK 文件名含候选标记，Android 包名仍按 profile 固定，同目标安装候选会覆盖原模型，不能并存。对外发布必须另选新版本，不要直接分发测试包。

预填充导出会用 ONNX Runtime CPU 对照 16 次单步推理，并用各自 KV 再解码一次。当前检查各位置隐藏向量与每头 KV 相对 L2，经验上限分别为 0.10 和 0.15，来自 v3 系列主机样本。该检查不能代替目标 NPU 的听感与性能验证。

新候选的导出回执必须包含六个 LM 文件的摘要和逐分片 PF16 误差，编译和打包时都会检查。旧候选回执没有此证据，必须重新生成。v79 原始归档使用独立的锁定资产路径，不追认历史数值验收。

## 维护边界

- 芯片身份和 QNN 编译编号只改 [SoC 注册表](../../crates/voice-hal/soc_registry.toml)。[目标解析器](../../tools/qnn-locdit-export/qnn_targets.py) 同时服务于编译和打包。架构 profile 使用默认编号。若同一架构需要不同编号，可将 profile ID 设为 `voxcpm2-npu-<注册表 id>`，在编译端同时指定相同的 `--profile` 和 `--arch`。显式芯片必须属于该架构并且已有兼容或验证记录。此选择不改变原有的硬件能力约束。
- 基础图名只维护在 [Full-NPU 模板](../profiles/_voxcpm2_qnn_full.toml)。[布局模块](../../tools/qnn-locdit-export/voxcpm_layout.py) 由此生成 B4 图名、单步和预填充输入、输出及共享权重集合。归档锁只校验原包，不用来推断新编译的图集合。
- 配方 ID 用于查找和命名。policy_sha256 只覆盖归一化后的有效精度及例外，改名不影响它。它不代表两份二进制相同。归档 TOML、模型和编译结果保留各自的摘要。
- 复刻旧包使用 --extract-apk 和原始锁。重新导出使用 --recipe 加已登记的基线或候选 ID，一律在新的输出目录重新生成 LM 校准缓存，执行当前质量检查。--candidate 仍可指定已登记候选的文件路径。用原始配方重新导出仍可能触发 LocEnc 质量门槛，不会自动放宽。
- 重建原目标时给打包器增加 --rebuild-recipe，强制使用新编译回执和候选输出目录。跨目标及候选配方默认如此。旧命令不加该参数仍能复刻 v79 原包。

用同一套策略验证归档与重建的路径差异，下面只生成计划。

```bash
python3 scripts/build-apk.py --no-local-config --profile voxcpm2-npu-v79 \
  --mode bbpack --recipe voxcpm2-v3 --rebuild-recipe --plan --json
```
