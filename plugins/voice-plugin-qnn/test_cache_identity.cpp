// Host regression test for PR #1 Review Item 1:
// Verifies FIPS 180-4 SHA-256 and proves switching W8A16 -> W8A8 -> W8A16 in one shared
// cache directory yields distinct graph-bound cache entries and selects the exact active graph.
#include "cache_identity.h"

#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

static void write_file(const std::string& path, const std::string& body) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f.write(body.data(), static_cast<std::streamsize>(body.size()));
    assert(f.good());
}

static std::string read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    assert(f.good());
    return std::string((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

int main() {
    // 1. Standard FIPS 180-4 SHA-256 test vectors
    {
        voice_qnn::Sha256 h;
        assert(h.final_hex() == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    }
    {
        voice_qnn::Sha256 h;
        const uint8_t msg[3] = {'a', 'b', 'c'};
        h.update(msg, 3);
        assert(h.final_hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    // 2. Shared cache directory regression: W8A16 -> W8A8 -> W8A16
    const std::string tmp = "/tmp/voice_qnn_cache_id_test_" + std::to_string(::getpid());
    const std::string rdir = tmp + "/runtime";
    const std::string cdir = tmp + "/cache";
    assert(::mkdir(tmp.c_str(), 0755) == 0);
    assert(::mkdir(rdir.c_str(), 0755) == 0);
    assert(::mkdir(cdir.c_str(), 0755) == 0);

    const std::string qnn_so = rdir + "/libQnnHtp.so";
    write_file(qnn_so, "QNN_HTP_RUNTIME_2.42.0_MOCK_BYTES");

    const uint8_t fp[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::string sg = "voxcpm2.locdit.b1";
    const std::string onnx_path = rdir + "/" + sg + ".onnx";

    // Step A: W8A16 export -> cache miss -> write W8A16 context
    write_file(onnx_path, "ONNX_GRAPH_PAYLOAD_W8A16_QUANT_RECIPE_V1");
    const std::string id_w8a16_a =
        voice_qnn::compute_graph_export_identity(rdir, fp, sg, 79, 20, onnx_path);
    assert(id_w8a16_a.size() == 16);
    const std::string ctx_w8a16_a =
        cdir + "/" + voice_qnn::build_qnn_cache_filename(fp, sg, 79, id_w8a16_a);
    assert(!voice_qnn::file_readable_regular(ctx_w8a16_a));
    write_file(ctx_w8a16_a, "COMPILED_CTX_W8A16");

    // Step B: Switch same path to W8A8 export in SAME cache dir -> MUST miss W8A16 & get distinct key
    write_file(onnx_path, "ONNX_GRAPH_PAYLOAD_W8A8_QUANT_RECIPE_V1");
    const std::string id_w8a8 =
        voice_qnn::compute_graph_export_identity(rdir, fp, sg, 79, 20, onnx_path);
    assert(id_w8a8.size() == 16);
    assert(id_w8a8 != id_w8a16_a);
    const std::string ctx_w8a8 =
        cdir + "/" + voice_qnn::build_qnn_cache_filename(fp, sg, 79, id_w8a8);
    assert(ctx_w8a8 != ctx_w8a16_a);
    assert(!voice_qnn::file_readable_regular(ctx_w8a8));
    write_file(ctx_w8a8, "COMPILED_CTX_W8A8");
    assert(read_file(ctx_w8a8) == "COMPILED_CTX_W8A8");

    // Step C: Switch back to W8A16 -> MUST hit original W8A16 cache, NOT W8A8!
    write_file(onnx_path, "ONNX_GRAPH_PAYLOAD_W8A16_QUANT_RECIPE_V1");
    const std::string id_w8a16_b =
        voice_qnn::compute_graph_export_identity(rdir, fp, sg, 79, 20, onnx_path);
    assert(id_w8a16_b == id_w8a16_a);
    const std::string ctx_w8a16_b =
        cdir + "/" + voice_qnn::build_qnn_cache_filename(fp, sg, 79, id_w8a16_b);
    assert(voice_qnn::file_readable_regular(ctx_w8a16_b));
    assert(read_file(ctx_w8a16_b) == "COMPILED_CTX_W8A16");

    // Step D: Adding external weights `.onnx.data` or upgrading QNN runtime invalidates cache key
    write_file(onnx_path + ".data", "EXTERNAL_WEIGHTS_BLOB_V1");
    const std::string id_ext =
        voice_qnn::compute_graph_export_identity(rdir, fp, sg, 79, 20, onnx_path);
    assert(id_ext != id_w8a16_a);

    write_file(qnn_so, "QNN_HTP_RUNTIME_2.45.0_UPGRADED");
    const std::string id_new_rt =
        voice_qnn::compute_graph_export_identity(rdir, fp, sg, 79, 20, onnx_path);
    assert(id_new_rt != id_ext);

    // 3. Precompiled bundle manifest identity binding (`accel_bundle_manifest.json`)
    const std::string bdir = tmp + "/precompiled";
    assert(::mkdir(bdir.c_str(), 0755) == 0);
    // 3. Verify precompiled bundle manifest identity binding (`accel_bundle_manifest.json`)
    //    including ONNX protobuf external weight refs (`EPContext(embed_mode=0)` + `TensorProto EXTERNAL`),
    //    runtime/compile binding, O_NOFOLLOW symlink rejection, and strict MiniJson grammar.
    auto pb_varint = [](uint64_t v) -> std::string {
        std::string out;
        do {
            uint8_t b = static_cast<uint8_t>(v & 0x7Fu);
            v >>= 7;
            if (v) b |= 0x80u;
            out.push_back(static_cast<char>(b));
        } while (v);
        return out;
    };
    auto pb_bytes = [&](uint32_t field, const std::string& payload) -> std::string {
        return pb_varint((static_cast<uint64_t>(field) << 3) | 2u) + pb_varint(payload.size()) + payload;
    };
    auto pb_int = [&](uint32_t field, uint64_t val) -> std::string {
        return pb_varint((static_cast<uint64_t>(field) << 3) | 0u) + pb_varint(val);
    };
    auto make_epctx_onnx = [&](int embed_mode, const std::string& ctx_val, int ir_ver = 10,
                               const std::string& sdk_ver = "v2.48.40.260702151143") -> std::string {
        std::string attr_embed = pb_bytes(1, "embed_mode") + pb_int(3, static_cast<uint64_t>(embed_mode));
        std::string attr_ctx = pb_bytes(1, "ep_cache_context") + pb_bytes(4, ctx_val);
        std::string node = pb_bytes(4, "EPContext") + pb_bytes(5, attr_embed) + pb_bytes(5, attr_ctx);
        if (!sdk_ver.empty()) {
            std::string attr_sdk = pb_bytes(1, "ep_sdk_version") + pb_bytes(4, sdk_ver);
            node += pb_bytes(5, attr_sdk);
        }
        std::string graph = pb_bytes(1, node);
        return pb_int(1, static_cast<uint64_t>(ir_ver)) + pb_bytes(7, graph);
    };

    const std::string ctx_name = sg + ".ctx.onnx";
    const std::string bin_name = sg + ".ctx_qnn.bin";
    write_file(bdir + "/" + ctx_name, make_epctx_onnx(0, bin_name));
    write_file(bdir + "/" + bin_name, "QNN_SHARED_WEIGHT_BINARY_V79");
    const std::string ctx_sha = voice_qnn::sha256_file_hex(bdir + "/" + ctx_name);
    const std::string bin_sha = voice_qnn::sha256_file_hex(bdir + "/" + bin_name);
    assert(ctx_sha.size() == 64 && bin_sha.size() == 64);

    // 3a. Missing manifest MUST fail-closed.
    std::string merr;
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));

    // 3b. Manifest omitting external `.ctx_qnn.bin` referenced by EPContext(embed_mode=0) MUST FAIL!
    const std::string fp_hex = voice_qnn::hex_fingerprint16(fp);
    const std::string copts_ok =
        "\"compile_options\":{\"htp_arch\":\"v79\",\"opt_mode\":\"3\",\"fp16_precision\":true,\"onnx_ir_version\":10},"
        "\"runtime_compat\":{\"qnn_sdk_version\":\"2.48.40\"}";
    const std::string missing_bin_manifest =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ","
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ctx_name + "\":\"" + ctx_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", missing_bin_manifest);
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));

    // 3c. Valid manifest with both `.ctx.onnx` AND `.ctx_qnn.bin` MUST pass.
    const std::string good_manifest =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ","
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ctx_name + "\":\"" + ctx_sha + "\",\"" +
        bin_name + "\":\"" + bin_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", good_manifest);
    assert(voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));

    // 3c2. fp16_precision=false, mismatched actual graph SDK/IR, and IR>10 MUST fail; v2.53.x LM MUST pass!
    const std::string bad_fp16 =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\","
        "\"compile_options\":{\"htp_arch\":\"v79\",\"opt_mode\":\"3\",\"fp16_precision\":false,\"onnx_ir_version\":10},"
        "\"runtime_compat\":{\"qnn_sdk_version\":\"2.48.40\"},"
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ctx_name + "\":\"" + ctx_sha + "\",\"" +
        bin_name + "\":\"" + bin_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", bad_fp16);
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));
    // Manifest claims 2.42.0 while actual graph has v2.48.40 -> MUST FAIL!
    const std::string bad_sdk_mismatch =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\","
        "\"compile_options\":{\"htp_arch\":\"v79\",\"opt_mode\":\"3\",\"fp16_precision\":true,\"onnx_ir_version\":10},"
        "\"runtime_compat\":{\"qnn_sdk_version\":\"2.42.0\"},"
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ctx_name + "\":\"" + ctx_sha + "\",\"" +
        bin_name + "\":\"" + bin_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", bad_sdk_mismatch);
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));
    // LM graph with v2.53.0.xxx (leading `v`) MUST PASS!
    const std::string lm_sg = "voxcpm2.base_lm.p0";
    const std::string lm_ctx = lm_sg + ".ctx.onnx";
    write_file(bdir + "/" + lm_ctx, make_epctx_onnx(1, "embedded", 10, "v2.53.0.260801"));
    const std::string lm_sha = voice_qnn::sha256_file_hex(bdir + "/" + lm_ctx);
    const std::string ok_lm_253 =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\","
        "\"compile_options\":{\"htp_arch\":\"v79\",\"opt_mode\":\"3\",\"fp16_precision\":true,\"onnx_ir_version\":10},"
        "\"runtime_compat\":{\"qnn_sdk_version\":\"v2.53.0.260801\"},"
        "\"subgraphs\":{\"" + lm_sg + "\":{\"files\":{\"" + lm_ctx + "\":\"" + lm_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", ok_lm_253);
    assert(voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", lm_sg, lm_ctx, "", &merr));
    // Actual graph with ir_version=13 (> 10 compat ceiling) MUST FAIL!
    const std::string ir13_ctx = "ir13.ctx.onnx";
    write_file(bdir + "/" + ir13_ctx, make_epctx_onnx(1, "embedded", 13, "v2.42.0.251225135753"));
    const std::string ir13_sha = voice_qnn::sha256_file_hex(bdir + "/" + ir13_ctx);
    const std::string bad_ir13 =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\","
        "\"compile_options\":{\"htp_arch\":\"v79\",\"opt_mode\":\"3\",\"fp16_precision\":true,\"onnx_ir_version\":10},"
        "\"runtime_compat\":{\"qnn_sdk_version\":\"2.42.0\"},"
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ir13_ctx + "\":\"" + ir13_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", bad_ir13);
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ir13_ctx, "", &merr));
    write_file(bdir + "/accel_bundle_manifest.json", good_manifest);

    // 3d. Cross-model fingerprint mismatch, target mismatch, and tampered external `.bin` MUST fail.
    uint8_t wrong_fp[16];
    std::memcpy(wrong_fp, fp, 16);
    wrong_fp[0] ^= 0xFFu;
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, wrong_fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v69", sg, ctx_name, "", &merr));
    write_file(bdir + "/" + bin_name, "SWAPPED_WEIGHT_BINARY");
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));
    write_file(bdir + "/" + bin_name, "QNN_SHARED_WEIGHT_BINARY_V79");

    // 3e. Symlinked artifact MUST be rejected by O_NOFOLLOW.
    const std::string real_bin = tmp + "/outside.bin";
    write_file(real_bin, "QNN_SHARED_WEIGHT_BINARY_V79");
    ::unlink((bdir + "/" + bin_name).c_str());
    assert(::symlink(real_bin.c_str(), (bdir + "/" + bin_name).c_str()) == 0);
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));
    ::unlink((bdir + "/" + bin_name).c_str());

    // 3f. TensorProto EXTERNAL `.onnx.data` inside a NESTED subgraph attribute `g` MUST be caught!
    //     And a graph with ZERO EPContext nodes OR 2 EPContext nodes where one omits `ep_sdk_version` MUST FAIL!
    const std::string ext_data = sg + ".onnx.data";
    std::string inner_entry = pb_bytes(1, "location") + pb_bytes(2, ext_data);
    std::string inner_tensor = pb_bytes(13, inner_entry) + pb_int(14, 1);
    std::string inner_graph = pb_bytes(5, inner_tensor);
    std::string attr_g = pb_bytes(1, "body") + pb_bytes(6, inner_graph);
    std::string outer_node = pb_bytes(4, "If") + pb_bytes(5, attr_g);
    std::string ep_node_ok =
        pb_bytes(4, "EPContext") +
        pb_bytes(5, pb_bytes(1, "embed_mode") + pb_int(3, 1)) +
        pb_bytes(5, pb_bytes(1, "ep_cache_context") + pb_bytes(4, "embedded")) +
        pb_bytes(5, pb_bytes(1, "ep_sdk_version") + pb_bytes(4, "v2.48.40.260702151143"));
    std::string ep_node_nosdk =
        pb_bytes(4, "EPContext") +
        pb_bytes(5, pb_bytes(1, "embed_mode") + pb_int(3, 1)) +
        pb_bytes(5, pb_bytes(1, "ep_cache_context") + pb_bytes(4, "embedded"));
    // 0 EPContext nodes -> MUST FAIL even if manifest lists all external data!
    std::string no_ep_model = pb_int(1, 10) + pb_bytes(7, pb_bytes(1, outer_node));
    write_file(bdir + "/" + ctx_name, no_ep_model);
    write_file(bdir + "/" + ext_data, "NESTED_EXTERNAL_DATA");
    {
        const std::string c_sha = voice_qnn::sha256_file_hex(bdir + "/" + ctx_name);
        const std::string d_sha = voice_qnn::sha256_file_hex(bdir + "/" + ext_data);
        const std::string m =
            "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
            "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ","
            "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ctx_name + "\":\"" + c_sha + "\",\"" +
            ext_data + "\":\"" + d_sha + "\"}}}}";
        write_file(bdir + "/accel_bundle_manifest.json", m);
        assert(!voice_qnn::verify_precompiled_bundle_manifest(
            bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));
    }
    // 2 EPContext nodes where 2nd omits `ep_sdk_version` -> MUST FAIL!
    std::string partial_ep_model =
        pb_int(1, 10) + pb_bytes(7, pb_bytes(1, ep_node_ok) + pb_bytes(1, ep_node_nosdk));
    write_file(bdir + "/" + ctx_name, partial_ep_model);
    {
        voice_qnn::OnnxCtxMetadata partial_meta;
        assert(!voice_qnn::inspect_onnx_ctx_file(bdir + "/" + ctx_name, &partial_meta, &merr));
    }
    // Valid EPContext + nested `If` subgraph with external tensor -> missing ext_data FAILS, present PASSES!
    std::string outer_model =
        pb_int(1, 10) + pb_bytes(7, pb_bytes(1, ep_node_ok) + pb_bytes(1, outer_node));
    write_file(bdir + "/" + ctx_name, outer_model);
    const std::string ext_ctx_sha = voice_qnn::sha256_file_hex(bdir + "/" + ctx_name);
    const std::string ext_data_sha = voice_qnn::sha256_file_hex(bdir + "/" + ext_data);
    const std::string ext_missing =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ","
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ctx_name + "\":\"" + ext_ctx_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", ext_missing);
    assert(!voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));
    const std::string ext_ok =
        "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
        "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ","
        "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + ctx_name + "\":\"" + ext_ctx_sha + "\",\"" +
        ext_data + "\":\"" + ext_data_sha + "\"}}}}";
    write_file(bdir + "/accel_bundle_manifest.json", ext_ok);
    assert(voice_qnn::verify_precompiled_bundle_manifest(
        bdir, fp, "qnn", "qnn:v79", sg, ctx_name, "", &merr));

    // 3g. Large (>70 MiB, simulating real 222 MiB v79 LocDiT B1) embedded EPContext(embed_mode=1)
    //     MUST succeed via zero-copy mmap without rejecting at 64 MiB!
    {
        const std::string big_name = sg + ".ctx.onnx";
        const std::string big_path = bdir + "/" + big_name;
        const size_t payload_sz = 72u * 1024u * 1024u;
        std::string attr_embed = pb_bytes(1, "embed_mode") + pb_int(3, 1);
        std::string attr_sdk = pb_bytes(1, "ep_sdk_version") + pb_bytes(4, "v2.42.0.251225135753");
        std::string attr_ctx_hdr =
            pb_bytes(1, "ep_cache_context") + pb_varint((4u << 3) | 2u) + pb_varint(payload_sz);
        const size_t attr_ctx_total = attr_ctx_hdr.size() + payload_sz;
        std::string node_prefix =
            pb_bytes(4, "EPContext") + pb_bytes(5, attr_embed) + pb_bytes(5, attr_sdk) +
            pb_varint((5u << 3) | 2u) + pb_varint(attr_ctx_total) + attr_ctx_hdr;
        const size_t node_total = node_prefix.size() + payload_sz;
        std::string graph_prefix = pb_varint((1u << 3) | 2u) + pb_varint(node_total) + node_prefix;
        const size_t graph_total = graph_prefix.size() + payload_sz;
        std::string model_prefix = pb_int(1, 10) + pb_varint((7u << 3) | 2u) + pb_varint(graph_total) + graph_prefix;
        // Write sparse/zero-filled 72 MiB embedded payload cleanly without holding 72 MiB in RAM.
        std::ofstream bf(big_path, std::ios::binary | std::ios::trunc);
        bf.write(model_prefix.data(), static_cast<std::streamsize>(model_prefix.size()));
        bf.seekp(static_cast<std::streamoff>(model_prefix.size() + payload_sz - 1));
        char zero = 0;
        bf.write(&zero, 1);
        bf.close();
        std::set<std::string> big_refs;
        assert(voice_qnn::extract_onnx_external_refs(big_path, &big_refs, &merr));
        assert(big_refs.empty());
    }

    // 3h. MiniJson strict RFC 8259 grammar: reject leading zeros (`01`) and non-RFC whitespace (`\f`, `\v`).
    voice_qnn::MiniJson j_out;
    assert(!voice_qnn::MiniJsonParser("{\"schema_version\": 01}").parse(&j_out));
    assert(!voice_qnn::MiniJsonParser("{\f\"schema_version\": 1}").parse(&j_out));
    assert(!voice_qnn::MiniJsonParser("{\v\"schema_version\": 1}").parse(&j_out));
    assert(voice_qnn::MiniJsonParser("{\"schema_version\": 0}").parse(&j_out));

    // 4. Strict LM I/O metadata helpers: parse_layer_index & validate_tensor_spec
    {
        uint32_t li = 99u;
        assert(voice_qnn::parse_layer_index("k_in_0", "k_in_", 14u, &li) && li == 0u);
        assert(voice_qnn::parse_layer_index("k_in_13", "k_in_", 14u, &li) && li == 13u);
        assert(!voice_qnn::parse_layer_index("k_in_14", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_foo", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_-1", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_+1", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_ 1", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_1 ", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_1x", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_4294967296", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_99999999999999999999", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("v_in_0", "k_in_", 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_0", nullptr, 14u, &li));
        assert(!voice_qnn::parse_layer_index("k_in_0", "k_in_", 14u, nullptr));

        // Valid LM shapes: x_in [1, 16, 2048] and k_in [1, 2, 256, 128]
        assert(voice_qnn::validate_tensor_spec(
            true, true, {1, 16, 2048}, std::vector<int64_t>{1, 16, 2048}, 16u * 2048u));
        assert(voice_qnn::validate_tensor_spec(
            true, true, {1, 2, 256, 128}, std::vector<int64_t>{1, 2, 256, 128}, 2u * 256u * 128u));
        // Transposed equal-numel shape MUST be rejected!
        assert(!voice_qnn::validate_tensor_spec(
            true, true, {1, 2048, 16}, std::vector<int64_t>{1, 16, 2048}, 16u * 2048u));
        // Flattened rank mismatch with equal numel MUST be rejected!
        assert(!voice_qnn::validate_tensor_spec(
            true, true, {16, 2048}, std::vector<int64_t>{1, 16, 2048}, 16u * 2048u));
        // Dynamic (-1) dim MUST be rejected!
        assert(!voice_qnn::validate_tensor_spec(
            true, true, {1, -1, 2048}, std::vector<int64_t>{1, 16, 2048}, 16u * 2048u));
        // Non-FLOAT32 (e.g. FLOAT16) MUST be rejected!
        assert(!voice_qnn::validate_tensor_spec(
            true, false, {1, 16, 2048}, std::vector<int64_t>{1, 16, 2048}, 16u * 2048u));
        // Non-tensor (e.g. sequence/map) MUST be rejected!
        assert(!voice_qnn::validate_tensor_spec(
            false, true, {1, 16, 2048}, std::vector<int64_t>{1, 16, 2048}, 16u * 2048u));
        // Host buffer length mismatch MUST be rejected!
        assert(!voice_qnn::validate_tensor_spec(
            true, true, {1, 16, 2048}, std::vector<int64_t>{1, 16, 2048}, 2048u));
    }

    // 5. Dirty-KV rewind clear-range helper (`compute_lm_kv_clear_range`)
    {
        uint32_t cs = 999u, cc = 999u, nv = 999u, nd = 999u;

        // 5a. Fresh init (`valid=0, dirty=0, pos=0`) -> 0 slots cleared.
        assert(voice_qnn::compute_lm_kv_clear_range(0u, 0u, 0u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 0u && cc == 0u && nv == 0u && nd == 0u);

        // 5b. Sequential advance (`valid=45, dirty=45, pos=45`) -> 0 slots cleared.
        assert(voice_qnn::compute_lm_kv_clear_range(45u, 45u, 45u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 45u && cc == 0u && nv == 45u && nd == 45u);

        // 5c. Warm rewind (`valid=90, dirty=90, pos=45`) -> clears exact [45..90) (45 slots).
        assert(voice_qnn::compute_lm_kv_clear_range(45u, 90u, 90u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 45u && cc == 45u && nv == 45u && nd == 45u);

        // 5d. Repeated rewind to same boundary (`valid=45, dirty=45, pos=45`) -> 0 slots cleared.
        assert(voice_qnn::compute_lm_kv_clear_range(45u, 45u, 45u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 45u && cc == 0u && nv == 45u && nd == 45u);

        // 5e. Deeper rewind (`valid=45, dirty=45, pos=12`) -> clears exact [12..45) (33 slots).
        assert(voice_qnn::compute_lm_kv_clear_range(12u, 45u, 45u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 12u && cc == 33u && nv == 12u && nd == 12u);

        // 5f. Full reset (`valid=90, dirty=90, pos=0`) -> clears exact [0..90).
        assert(voice_qnn::compute_lm_kv_clear_range(0u, 90u, 90u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 0u && cc == 90u && nv == 0u && nd == 0u);

        // 5g. Post-error conservative recovery (`valid=0, dirty=256, pos=0`) -> clears full [0..256).
        assert(voice_qnn::compute_lm_kv_clear_range(0u, 0u, 256u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 0u && cc == 256u && nv == 0u && nd == 0u);

        // 5h. Dirty > max_seq clamped safely to max_seq.
        assert(voice_qnn::compute_lm_kv_clear_range(0u, 0u, 999u, 256u, &cs, &cc, &nv, &nd));
        assert(cs == 0u && cc == 256u && nv == 0u && nd == 0u);

        // 5i. Out-of-order jump (`pos > valid_len`), `pos >= max_seq`, or NULL outputs MUST be rejected.
        assert(!voice_qnn::compute_lm_kv_clear_range(46u, 45u, 90u, 256u, &cs, &cc, &nv, &nd));
        assert(!voice_qnn::compute_lm_kv_clear_range(1u, 0u, 256u, 256u, &cs, &cc, &nv, &nd));
        assert(!voice_qnn::compute_lm_kv_clear_range(256u, 256u, 256u, 256u, &cs, &cc, &nv, &nd));
        assert(!voice_qnn::compute_lm_kv_clear_range(0u, 0u, 0u, 256u, nullptr, &cc, &nv, &nd));
    }

    // 6. Strict `cdir` scoping for CLI online source `.onnx` (`resolve_online_source_onnx`)
    {
        const std::string o_rdir = tmp + "/online_rdir";
        const std::string o_cdir = tmp + "/online_cdir";
        assert(::mkdir(o_rdir.c_str(), 0755) == 0);
        assert(::mkdir(o_cdir.c_str(), 0755) == 0);

        const std::string osg = "voxcpm2.locenc.b1";
        write_file(o_rdir + "/" + osg + ".onnx", "STALE_RUNTIME_DIR_ONNX");

        // 6a. Isolated `cdir != rdir` MUST ignore `rdir/<sg>.onnx` even when present!
        std::string resolved = "sentinel";
        assert(!voice_qnn::resolve_online_source_onnx(o_rdir, o_cdir, osg, &resolved));
        assert(resolved.empty());

        // 6b. When `cdir == rdir`, finds `<cdir>/<sg>.onnx` cleanly.
        assert(voice_qnn::resolve_online_source_onnx(o_rdir, o_rdir, osg, &resolved));
        assert(resolved == o_rdir + "/" + osg + ".onnx");

        // 6c. When `cdir != rdir` and `cdir/<sg>.onnx` exists, resolves ONLY `cdir/<sg>.onnx`.
        write_file(o_cdir + "/" + osg + ".onnx", "EXPLICIT_CDIR_ONNX");
        assert(voice_qnn::resolve_online_source_onnx(o_rdir, o_cdir, osg, &resolved));
        assert(resolved == o_cdir + "/" + osg + ".onnx");

        // 6d. Empty `cdir`, unsafe `sg`, or NULL `out_path` MUST be rejected.
        assert(!voice_qnn::resolve_online_source_onnx(o_rdir, "", osg, &resolved));
        assert(!voice_qnn::resolve_online_source_onnx(o_rdir, o_cdir, "../escape", &resolved));
        assert(!voice_qnn::resolve_online_source_onnx(o_rdir, o_cdir, osg, nullptr));
    }

    // 7. `compile_options.lm_max_seq` validation & extraction in `verify_precompiled_bundle_manifest`
    {
        const std::string kv_dir = tmp + "/kv512_bundle";
        assert(::mkdir(kv_dir.c_str(), 0755) == 0);
        const std::string ctx_name = "voxcpm2.base_lm.p0.ctx.onnx";
        const std::string bin_name = "voxcpm2.base_lm.p0.ctx_qnn.bin";
        write_file(kv_dir + "/" + bin_name, "FAKE_QNN_BIN_KV512");
        write_file(kv_dir + "/" + ctx_name, make_epctx_onnx(0, bin_name, 10, "v2.48.40.260702151143"));
        const std::string c_sha = voice_qnn::sha256_file_hex(kv_dir + "/" + ctx_name);
        const std::string b_sha = voice_qnn::sha256_file_hex(kv_dir + "/" + bin_name);
        const std::string fp_hex = voice_qnn::hex_fingerprint16(fp);

        auto write_manifest = [&](const std::string& extra_opt) {
            std::string json =
                "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\","
                "\"target_tag\":\"qnn:v79\",\"model_fp\":\"" + fp_hex + "\","
                "\"compile_options\":{\"htp_arch\":\"v79\",\"opt_mode\":\"3\","
                "\"fp16_precision\":true,\"onnx_ir_version\":10" + extra_opt + "},"
                "\"runtime_compat\":{\"qnn_sdk_version\":\"2.48.40\"},"
                "\"subgraphs\":{\"voxcpm2.base_lm.p0\":{\"onnx_ir_version\":10,"
                "\"qnn_sdk_version\":\"2.48.40\",\"files\":{\"" +
                ctx_name + "\":\"" + c_sha + "\",\"" + bin_name + "\":\"" + b_sha + "\"}}}}";
            write_file(kv_dir + "/accel_bundle_manifest.json", json);
        };

        // 7a. Legacy manifest omitting `lm_max_seq` -> succeeds with out_manifest_lm_max_seq == 0.
        write_manifest("");
        size_t parsed_kv = 999u;
        std::string err;
        assert(voice_qnn::verify_precompiled_bundle_manifest(
            kv_dir, fp, "qnn", "qnn:v79", "voxcpm2.base_lm.p0", ctx_name, "", &err, &parsed_kv));
        assert(parsed_kv == 0u);

        // 7b. Explicit `lm_max_seq: 512` -> succeeds with out_manifest_lm_max_seq == 512.
        write_manifest(",\"lm_max_seq\":512");
        assert(voice_qnn::verify_precompiled_bundle_manifest(
            kv_dir, fp, "qnn", "qnn:v79", "voxcpm2.base_lm.p0", ctx_name, "", &err, &parsed_kv));
        assert(parsed_kv == 512u);

        // 7c. Out-of-range or non-integer `lm_max_seq` MUST be rejected!
        for (const char* bad : {",\"lm_max_seq\":32", ",\"lm_max_seq\":99999", ",\"lm_max_seq\":\"512\""}) {
            write_manifest(bad);
            err.clear();
            assert(!voice_qnn::verify_precompiled_bundle_manifest(
                kv_dir, fp, "qnn", "qnn:v79", "voxcpm2.base_lm.p0", ctx_name, "", &err, &parsed_kv));
            assert(err.find("lm_max_seq") != std::string::npos);
        }
    }

    // Cleanup temp files
    std::string rm_cmd = "rm -rf " + tmp;
    (void)std::system(rm_cmd.c_str());
    std::cout << "test_cache_identity: ALL PASSED (W8A16=" << id_w8a16_a << ", W8A8=" << id_w8a8
              << ", ext=" << id_ext << ")\n";
    return 0;
}
