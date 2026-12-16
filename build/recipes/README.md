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
args=(--profile voxcpm2-npu-v79 --mode model-pack --recipe voxcpm2-v3
      --version v3 --build-number 3 --release-naming --out-dir target/rebuilt-v3
      --model "$DIR/voxcpm2.qtts" --graph-dir "$DIR")
python3 scripts/build-apk.py "${args[@]}" --doctor --json
# ready 为 true 后执行
python3 scripts/build-apk.py "${args[@]}"
```

也可以用锁定的完整 QTTS 和已编译的单一图目录，打包器会裁剪并验证 slim QTTS。配方模式检查输入与实际暂存的 13 个图文件、5 份共享权重、模型摘要、SDK 和 KV 长度，并将配方和锁写入本地 build-receipt.json。用同一签名和构建工具重打后，可比对 reference_apk_sha256。该模式用于历史复刻，不能据此宣称新版本通过了音质验证。

## 实验与新版本

当前导出器重放 v3 的 LocEnc 会触发现行数值门槛。实测原始 W4 B1 余弦相似度 0.99443，要求大于 0.995。旧 LM 缓存缺少 KV 长度。请保留旧包，使用[独立候选](candidates/v3-locenc-mixed.toml)重做校准。候选保留 LocEnc 输出与 down 投影的 INT8 保护，继承 v3 的浮点例外。相较旧包还包含 LM 校准流程升级，不能将整体变化只归因于 LocEnc。

使用带 PyTorch、safetensors、ONNX、ORT 和 QNN EP 的导出环境。HF_DIR 应包含 model.safetensors、config.json 和 tokenizer.json，CACHE_DIR 应包含锁定的 _calib_v2_cache.npz。候选输出目录必须尚未创建。

```bash
TOOLS=tools/qnn-locdit-export
python3 "$TOOLS/model_recipe.py" --candidate build/recipes/candidates/v3-locenc-mixed.toml \
  --hf-dir "$HF_DIR" --cache-dir "$CACHE_DIR" --out-dir target/v3-trial-onnx
python3 "$TOOLS/compile_htp_offline.py" --arch v79 --full-npu-b4 \
  --in-dir target/v3-trial-onnx --out-dir target/v3-trial-graphs \
  --model-fp 6e2691e2ae78566b1049c7555a5a1a3a --qnn-sdk-version 2.48.40
```

两条命令均支持 --dry-run。第一步成功后才会写出 export-receipt.json。第二步按回执核对全部输入并把来源写入 htp_manifest.json。B4 解码图由单步图派生，每个 LM 分片共用一份权重，LocDiT 和 LocEnc 各共享一份。prefill_tokens 表示预填充长度，与浮点精度无关。

新编译的产物可能因图名、工具链或编译过程发生变化。保留候选回执和完整产物，完成逐层差异、听感、持续播放欠载与功耗验证后再评审新 ID 和新锁文件。不要重写 v3 锁来消除校验错误。未指定配方的传统 B1 或一体包构建不提供基线一致性保证。更新 Core 无需修改配方。

## 候选打包和回执

只有登记到 candidates/ 的配方才可以按名称打包。编译器在四路模式下要求完整导出回执，检查十份输入的名称与摘要。候选打包检查编译清单对应的后端、SDK、全部图与权重，防止实验目录混用。以下示例只做预检，使用新的测试版本号和单独输出目录，不会更新手机。

```bash
python3 scripts/build-apk.py --profile voxcpm2-npu-v79 --mode model-pack \
  --recipe v3-locenc-mixed --graph-dir target/v3-trial-graphs \
  --model "$DIR/voxcpm2.qtts" --version v4 --build-number 4 \
  --out-dir target/v3-trial-pack --doctor --json
```

旧的 v79 ModelPack --full-npu-b4 选项默认选择 voxcpm2-v3。普通 B1 构建不变。摘要防止误混文件；导出与编译回执必须来自可信构建环境，不能用作第三方签名凭证。
