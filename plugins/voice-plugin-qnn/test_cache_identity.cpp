// Host regression test for PR #1 Review Item 1:
// Verifies FIPS 180-4 SHA-256 and proves switching W8A16 -> W8A8 -> W8A16 in one shared
// cache directory yields distinct graph-bound cache entries and selects the exact active graph.
#include "../common/cache_identity.h"
#include "src/qnn_perf.h"
#include "graph_plan.h"

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <pthread.h>
#include <string>
#include <thread>
#include <vector>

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
    const char* env_tmp = std::getenv("TMPDIR");
    const std::string tmp_root =
        (env_tmp != nullptr && env_tmp[0] != '\0') ? std::string(env_tmp) : std::string("/tmp");
    const std::string tmp =
        voice_qnn::join_path_simple(tmp_root, "voice_qnn_cache_id_test_" + std::to_string(::getpid()));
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

    // 3i. extra_optional_filenames verification in verify_precompiled_bundle_manifest
    {
        const std::string edir = tmp + "/extra_sib";
        assert(::mkdir(edir.c_str(), 0755) == 0);
        const std::string esg = "test.rec", epri = esg + ".ctx.onnx", ev8 = esg + ".v8.ctx.onnx", ebin = esg + ".v8.bin";
        write_file(edir + "/" + epri, make_epctx_onnx(1, "embedded", 10, "v2.48.40.260702151143"));
        write_file(edir + "/" + ev8, make_epctx_onnx(0, ebin, 10, "v2.48.40.260702151143"));
        write_file(edir + "/" + ebin, "V8_EXT_BIN");
        const std::string p_sha = voice_qnn::sha256_file_hex(edir + "/" + epri);
        const std::string v_sha = voice_qnn::sha256_file_hex(edir + "/" + ev8);
        const std::string b_sha = voice_qnn::sha256_file_hex(edir + "/" + ebin);
        auto write_em = [&](const std::string& fj) {
            write_file(edir + "/accel_bundle_manifest.json",
                       "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
                       "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ",\"subgraphs\":{\"" + esg + "\":{\"files\":{" + fj + "}}}}");
        };
        write_em("\"" + epri + "\":\"" + p_sha + "\"");
        assert(!voice_qnn::verify_precompiled_bundle_manifest(edir, fp, "qnn", "qnn:v79", esg, epri, "", &merr, nullptr, {ev8}));
        write_em("\"" + epri + "\":\"" + p_sha + "\",\"" + ev8 + "\":\"" + v_sha + "\"");
        assert(!voice_qnn::verify_precompiled_bundle_manifest(edir, fp, "qnn", "qnn:v79", esg, epri, "", &merr, nullptr, {ev8}));
        assert(!voice_qnn::verify_precompiled_bundle_manifest(edir, fp, "qnn", "qnn:v79", esg, epri, "", &merr, nullptr, {"../bad.ctx.onnx"}));
        write_em("\"" + epri + "\":\"" + p_sha + "\",\"" + ev8 + "\":\"" + v_sha + "\",\"" + ebin + "\":\"" + b_sha + "\"");
        assert(voice_qnn::verify_precompiled_bundle_manifest(edir, fp, "qnn", "qnn:v79", esg, epri, "", &merr, nullptr, {"", ev8, ev8}));
        write_file(edir + "/" + ev8, make_epctx_onnx(0, ebin, 10, "v2.42.0.251225135753"));
        write_em("\"" + epri + "\":\"" + p_sha + "\",\"" + ev8 + "\":\"" + voice_qnn::sha256_file_hex(edir + "/" + ev8) + "\",\"" + ebin + "\":\"" + b_sha + "\"");
        assert(!voice_qnn::verify_precompiled_bundle_manifest(edir, fp, "qnn", "qnn:v79", esg, epri, "", &merr, nullptr, {ev8}));
    }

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

        // 7b. Explicit `lm_max_seq` values up to physical model capacity (24576) succeed.
        for (const size_t valid_kv : {512u, 6144u, 24576u}) {
            write_manifest(",\"lm_max_seq\":" + std::to_string(valid_kv));
            assert(voice_qnn::verify_precompiled_bundle_manifest(
                kv_dir, fp, "qnn", "qnn:v79", "voxcpm2.base_lm.p0", ctx_name, "", &err, &parsed_kv));
            assert(parsed_kv == valid_kv);
        }

        // 7c. Out-of-range or non-integer `lm_max_seq` MUST be rejected!
        for (const char* bad : {",\"lm_max_seq\":32", ",\"lm_max_seq\":24577", ",\"lm_max_seq\":99999", ",\"lm_max_seq\":\"512\""}) {
            write_manifest(bad);
            err.clear();
            assert(!voice_qnn::verify_precompiled_bundle_manifest(
                kv_dir, fp, "qnn", "qnn:v79", "voxcpm2.base_lm.p0", ctx_name, "", &err, &parsed_kv));
            assert(err.find("lm_max_seq") != std::string::npos);
        }
    }

    // 8. Model-agnostic graph reflection & hot-path matching (`graph_plan.h`)
    {
        auto td = [](const std::string& name, std::vector<int64_t> shape,
                     bool is_tensor = true, bool is_f32 = true) {
            voice_qnn::TensorDesc d;
            d.name = name;
            d.is_tensor = is_tensor;
            d.is_float32 = is_f32;
            d.shape = std::move(shape);
            return d;
        };
        auto make_kv_io = [&](uint32_t layers, size_t B, size_t S, size_t H,
                              size_t KV, size_t max_seq, size_t HD, bool has_rope) {
            std::vector<voice_qnn::TensorDesc> ins;
            std::vector<voice_qnn::TensorDesc> outs;
            const int64_t bi = static_cast<int64_t>(B);
            const int64_t si = static_cast<int64_t>(S);
            const int64_t hi = static_cast<int64_t>(H);
            const int64_t kvi = static_cast<int64_t>(KV);
            const int64_t msi = static_cast<int64_t>(max_seq);
            const int64_t hdi = static_cast<int64_t>(HD);
            ins.push_back(td("x_in", {bi, si, hi}));
            ins.push_back(td("attn_mask", {bi, 1, si, msi + si}));
            if (has_rope) {
                ins.push_back(td("cos_t", {bi, 1, si, hdi}));
                ins.push_back(td("sin_t", {bi, 1, si, hdi}));
            }
            outs.push_back(td("x_out", {bi, si, hi}));
            for (uint32_t l = 0; l < layers; ++l) {
                const std::string idx = std::to_string(l);
                ins.push_back(td("k_in_" + idx, {bi, kvi, msi, hdi}));
                ins.push_back(td("v_in_" + idx, {bi, kvi, msi, hdi}));
                outs.push_back(td("k_out_" + idx, {bi, kvi, si, hdi}));
                outs.push_back(td("v_out_" + idx, {bi, kvi, si, hdi}));
            }
            return std::make_pair(std::move(ins), std::move(outs));
        };
        auto make_in = [](const char* name, float* buf, std::initializer_list<uint32_t> dims) {
            VoiceTensorIn t{};
            t.name = name;
            t.data = buf;
            t.rank = static_cast<uint32_t>(dims.size());
            size_t i = 0;
            for (uint32_t d : dims) t.dims[i++] = d;
            return t;
        };
        auto make_out = [](const char* name, float* buf, std::initializer_list<uint32_t> dims) {
            VoiceTensorOut t{};
            t.name = name;
            t.data = buf;
            t.rank = static_cast<uint32_t>(dims.size());
            size_t i = 0;
            for (uint32_t d : dims) t.dims[i++] = d;
            return t;
        };

        // 8a. checked_shape_numel
        size_t numel = 0u;
        assert(voice_qnn::checked_shape_numel({4, 8, 64}, &numel) && numel == 2048u);
        assert(!voice_qnn::checked_shape_numel({}, &numel));
        assert(!voice_qnn::checked_shape_numel({4, 0, 64}, &numel));
        assert(!voice_qnn::checked_shape_numel({4, -1, 64}, &numel));
        assert(!voice_qnn::checked_shape_numel({10000000000LL, 10000000000LL}, &numel));
        assert(!voice_qnn::checked_shape_numel({2, 3}, nullptr));

        // 8b. VoxCPM2 LocDiT B1 (mixed dim[0] = {4,2,4,8} -> static_batch=1, all unbatched)
        {
            std::vector<voice_qnn::TensorDesc> ins{
                td("x_in", {4, 64}),
                td("mu_in", {2, 1024}),
                td("cond_in", {4, 64}),
                td("sin_t", {1, 1024}),
                td("sin_dt", {1, 1024}),
            };
            std::vector<voice_qnn::TensorDesc> outs{td("vel_out", {8, 64})};
            assert(voice_qnn::classify_exec_mode(ins) == voice_qnn::ExecMode::Stateless);

            voice_qnn::StatelessPlan plan;
            std::string err;
            assert(voice_qnn::build_stateless_plan(ins, outs, 4u, &plan, &err));
            assert(plan.static_batch == 1u);
            for (const auto& s : plan.inputs) assert(!s.batched);
            for (const auto& s : plan.outputs) assert(!s.batched);

            float dummy = 0.0f;
            VoiceTensorIn call_in[5] = {
                make_in("x_in", &dummy, {4, 64}),
                make_in("mu_in", &dummy, {2, 1024}),
                make_in("cond_in", &dummy, {4, 64}),
                make_in("sin_t", &dummy, {1, 1024}),
                make_in("sin_dt", &dummy, {1, 1024}),
            };
            VoiceTensorOut call_out[1] = {make_out("vel_out", &dummy, {8, 64})};
            uint32_t in_map[5]{}, out_map[1]{};
            size_t in_copy[5]{}, out_copy[1]{};
            assert(voice_qnn::match_stateless_call(
                plan, 1u, call_in, 5u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
            assert(in_copy[0] == 256u && in_copy[1] == 2048u && in_copy[3] == 1024u && out_copy[0] == 512u);
            // Wrong batch_size, shape, duplicate, unknown, NULL, count MUST fail
            assert(!voice_qnn::match_stateless_call(
                plan, 2u, call_in, 5u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
            assert(!voice_qnn::match_stateless_call(
                plan, 0u, call_in, 5u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
            call_in[0].dims[1] = 32u;
            assert(!voice_qnn::match_stateless_call(
                plan, 1u, call_in, 5u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
            call_in[0].dims[1] = 64u;
            call_in[2].name = "x_in";
            assert(!voice_qnn::match_stateless_call(
                plan, 1u, call_in, 5u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
            call_in[2].name = "bogus";
            assert(!voice_qnn::match_stateless_call(
                plan, 1u, call_in, 5u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
            call_in[2].name = "cond_in";
            call_in[2].data = nullptr;
            assert(!voice_qnn::match_stateless_call(
                plan, 1u, call_in, 5u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
            call_in[2].data = &dummy;
            assert(!voice_qnn::match_stateless_call(
                plan, 1u, call_in, 4u, call_out, 1u, in_map, out_map, in_copy, out_copy, &err));
        }

        // 8c. VoxCPM2 LocDiT B4 (shared batch=4, sin_t/sin_dt unbatched; exact, partial, pre-padded, reordered)
        {
            std::vector<voice_qnn::TensorDesc> ins{
                td("x_in", {4, 4, 64}),
                td("mu_in", {4, 2, 1024}),
                td("cond_in", {4, 4, 64}),
                td("sin_t", {1, 1024}),
                td("sin_dt", {1, 1024}),
            };
            std::vector<voice_qnn::TensorDesc> outs{td("vel_out", {4, 8, 64})};
            voice_qnn::StatelessPlan plan;
            std::string err;
            assert(voice_qnn::build_stateless_plan(ins, outs, 4u, &plan, &err));
            assert(plan.static_batch == 4u);
            assert(plan.inputs[0].batched && plan.inputs[1].batched && plan.inputs[2].batched);
            assert(!plan.inputs[3].batched && !plan.inputs[4].batched);
            assert(plan.outputs[0].batched);

            float dummy = 0.0f;
            uint32_t in_map[5]{}, out_map[1]{};
            size_t in_copy[5]{}, out_copy[1]{};
            // Exact batch=4
            VoiceTensorIn call_b4[5] = {
                make_in("x_in", &dummy, {4, 4, 64}),
                make_in("mu_in", &dummy, {4, 2, 1024}),
                make_in("cond_in", &dummy, {4, 4, 64}),
                make_in("sin_t", &dummy, {1, 1024}),
                make_in("sin_dt", &dummy, {1, 1024}),
            };
            VoiceTensorOut out_b4[1] = {make_out("vel_out", &dummy, {4, 8, 64})};
            assert(voice_qnn::match_stateless_call(
                plan, 4u, call_b4, 5u, out_b4, 1u, in_map, out_map, in_copy, out_copy, &err));
            assert(in_copy[0] == 1024u && in_copy[1] == 8192u && in_copy[3] == 1024u && out_copy[0] == 2048u);

            // Partial batch=2 with tight dims[0]=2 (reordered inputs!)
            VoiceTensorIn call_b2[5] = {
                make_in("sin_dt", &dummy, {1, 1024}),
                make_in("cond_in", &dummy, {2, 4, 64}),
                make_in("x_in", &dummy, {2, 4, 64}),
                make_in("sin_t", &dummy, {1, 1024}),
                make_in("mu_in", &dummy, {2, 2, 1024}),
            };
            VoiceTensorOut out_b2[1] = {make_out("vel_out", &dummy, {2, 8, 64})};
            assert(voice_qnn::match_stateless_call(
                plan, 2u, call_b2, 5u, out_b2, 1u, in_map, out_map, in_copy, out_copy, &err));
            assert(in_map[0] == 2u && in_map[1] == 4u && in_map[2] == 1u && in_map[3] == 3u && in_map[4] == 0u);
            assert(in_copy[0] == 512u && in_copy[1] == 4096u && in_copy[3] == 1024u && out_copy[0] == 1024u);

            // Partial batch=2 with pre-padded dims[0]=4
            assert(voice_qnn::match_stateless_call(
                plan, 2u, call_b4, 5u, out_b4, 1u, in_map, out_map, in_copy, out_copy, &err));
            assert(in_copy[0] == 1024u && out_copy[0] == 2048u);

            // Mismatched lanes between inputs and outputs (2 vs 4) MUST fail
            assert(!voice_qnn::match_stateless_call(
                plan, 2u, call_b2, 5u, out_b4, 1u, in_map, out_map, in_copy, out_copy, &err));
            // Mismatched lanes between two inputs (2 vs 4) MUST fail
            call_b2[1].dims[0] = 4u;
            assert(!voice_qnn::match_stateless_call(
                plan, 2u, call_b2, 5u, out_b2, 1u, in_map, out_map, in_copy, out_copy, &err));
            // batch_size=5 > static_batch=4 MUST fail
            assert(!voice_qnn::match_stateless_call(
                plan, 5u, call_b4, 5u, out_b4, 1u, in_map, out_map, in_copy, out_copy, &err));
        }

        // 8d. VoxCPM2 LocEnc B1 & B4
        {
            voice_qnn::StatelessPlan p1, p4;
            std::string err;
            assert(voice_qnn::build_stateless_plan(
                {td("patch_feat", {1, 4, 64})}, {td("lm_embed", {1, 2048})}, 4u, &p1, &err));
            assert(p1.static_batch == 1u && !p1.inputs[0].batched && !p1.outputs[0].batched);

            assert(voice_qnn::build_stateless_plan(
                {td("patch_feat", {4, 4, 64})}, {td("lm_embed", {4, 2048})}, 4u, &p4, &err));
            assert(p4.static_batch == 4u && p4.inputs[0].batched && p4.outputs[0].batched);
        }

        // 8e. Arbitrary non-VoxCPM stateless graphs (Ming DiT ranks 1..4 & AudioVAE),
        //     temporal reduction / max_batch cap regressions, + negative plan cases
        {
            voice_qnn::StatelessPlan p_dit, p_vae, p_large, p_r1, p_red16, p_red4, p_cap;
            std::string err;
            assert(voice_qnn::build_stateless_plan(
                {td("latent", {3, 16, 8, 64}), td("timestep", {3}), td("cond", {3, 16, 128}), td("scale", {1, 64})},
                {td("denoised", {3, 16, 8, 64}), td("aux", {3, 64})},
                4u, &p_dit, &err));
            assert(p_dit.static_batch == 3u);
            assert(p_dit.inputs[0].batched && !p_dit.inputs[1].batched && p_dit.inputs[2].batched && !p_dit.inputs[3].batched);
            assert(p_dit.outputs[0].batched && p_dit.outputs[1].batched);

            assert(voice_qnn::build_stateless_plan(
                {td("mel", {1, 128, 32})}, {td("pcm", {1, 8192})}, 4u, &p_vae, &err));
            assert(p_vae.static_batch == 1u);

            // Temporal reduction graphs: only inputs have dim[0] > 1 -> static_batch MUST stay 1!
            assert(voice_qnn::build_stateless_plan(
                {td("frames", {16, 64})}, {td("pooled", {1, 64})}, 4u, &p_red16, &err));
            assert(p_red16.static_batch == 1u && !p_red16.inputs[0].batched && !p_red16.outputs[0].batched);

            assert(voice_qnn::build_stateless_plan(
                {td("frames", {4, 64})}, {td("pooled", {1, 64})}, 4u, &p_red4, &err));
            assert(p_red4.static_batch == 1u && !p_red4.inputs[0].batched && !p_red4.outputs[0].batched);
            {
                float dummy = 0.0f;
                VoiceTensorIn partial_in[1] = {make_in("frames", &dummy, {1, 64})};
                VoiceTensorOut pooled_out[1] = {make_out("pooled", &dummy, {1, 64})};
                uint32_t in_map[1]{}, out_map[1]{};
                size_t in_copy[1]{}, out_copy[1]{};
                assert(!voice_qnn::match_stateless_call(
                    p_red4, 1u, partial_in, 1u, pooled_out, 1u, in_map, out_map, in_copy, out_copy, &err));
                VoiceTensorIn full_in[1] = {make_in("frames", &dummy, {4, 64})};
                assert(voice_qnn::match_stateless_call(
                    p_red4, 1u, full_in, 1u, pooled_out, 1u, in_map, out_map, in_copy, out_copy, &err));
                assert(in_copy[0] == 256u && out_copy[0] == 64u);
            }

            // Batch dim > max_batch stays unbatched (static_batch == 1)
            assert(voice_qnn::build_stateless_plan(
                {td("patch_feat", {8, 4, 64})}, {td("lm_embed", {8, 2048})}, 4u, &p_cap, &err));
            assert(p_cap.static_batch == 1u && !p_cap.inputs[0].batched && !p_cap.outputs[0].batched);

            // Batch dim > 64 stays unbatched (static_batch == 1)
            assert(voice_qnn::build_stateless_plan(
                {td("frames", {128, 64})}, {td("probs", {128, 10})}, 64u, &p_large, &err));
            assert(p_large.static_batch == 1u && !p_large.inputs[0].batched);

            // Rank-1-only stays unbatched
            assert(voice_qnn::build_stateless_plan(
                {td("vec", {64})}, {td("out", {64})}, 4u, &p_r1, &err));
            assert(p_r1.static_batch == 1u && !p_r1.inputs[0].batched);

            // Negative build_stateless_plan cases
            voice_qnn::StatelessPlan bad;
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 4})}, {td("y", {1, 4})}, 0u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 4})}, {}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("", {1, 4})}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 4}), td("x", {1, 4})}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 4})}, {td("y", {1, 4}), td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 4}, false, true)}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 4}, true, false)}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {})}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 2, 3, 4, 5})}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, -1})}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 0})}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {10000000000LL, 10000000000LL})}, {td("y", {1, 4})}, 4u, &bad, &err));
            assert(!voice_qnn::build_stateless_plan({td("x", {1, 4})}, {td("y", {1, 4})}, 4u, nullptr, &err));
        }

        // 8f. infer_kv_spec & kv_sibling_compatible: VoxCPM2 BaseLM, ResLM, and Ming 3.0 24L shard
        {
            std::string err;
            // VoxCPM2 BaseLM (L=14, H=2048, KV=2, HD=128, max_seq=256, rope=true)
            auto [base_in, base_out] = make_kv_io(14u, 1u, 1u, 2048u, 2u, 256u, 128u, true);
            assert(voice_qnn::classify_exec_mode(base_in) == voice_qnn::ExecMode::KvStateful);
            voice_qnn::KvSpec base_spec;
            assert(voice_qnn::infer_kv_spec(base_in, base_out, 1u, 64u, 4096u, &base_spec, &err));
            assert(base_spec.layers == 14u && base_spec.has_rope && base_spec.hidden_dim == 2048u &&
                   base_spec.kv_heads == 2u && base_spec.head_dim == 128u &&
                   base_spec.max_seq == 256u && base_spec.seq_len == 1u && base_spec.batch == 1u);

            auto [base_pf_in, base_pf_out] = make_kv_io(14u, 1u, 16u, 2048u, 2u, 256u, 128u, true);
            voice_qnn::KvSpec base_pf_spec;
            assert(voice_qnn::infer_kv_spec(base_pf_in, base_pf_out, 1u, 64u, 4096u, &base_pf_spec, &err));
            assert(voice_qnn::kv_sibling_compatible(base_spec, base_pf_spec, true, 1u));
            assert(!voice_qnn::kv_sibling_compatible(base_spec, base_pf_spec, false, 1u));

            auto [base_b4_in, base_b4_out] = make_kv_io(14u, 4u, 1u, 2048u, 2u, 256u, 128u, true);
            voice_qnn::KvSpec base_b4_spec;
            assert(voice_qnn::infer_kv_spec(base_b4_in, base_b4_out, 4u, 64u, 4096u, &base_b4_spec, &err));
            assert(voice_qnn::kv_sibling_compatible(base_spec, base_b4_spec, false, 4u));
            assert(!voice_qnn::kv_sibling_compatible(base_spec, base_b4_spec, true, 4u));
            assert(!voice_qnn::kv_sibling_compatible(base_spec, base_b4_spec, false, 1u));

            // VoxCPM2 ResLM (L=8, H=2048, KV=2, HD=128, max_seq=256, rope=false)
            auto [res_in, res_out] = make_kv_io(8u, 1u, 1u, 2048u, 2u, 256u, 128u, false);
            voice_qnn::KvSpec res_spec;
            assert(voice_qnn::infer_kv_spec(res_in, res_out, 1u, 64u, 4096u, &res_spec, &err));
            assert(res_spec.layers == 8u && !res_spec.has_rope && res_spec.hidden_dim == 2048u);
            assert(!voice_qnn::kv_sibling_compatible(base_spec, res_spec, false, 1u));

            // Synthetic Ming 3.0 24L shard (L=4, H=896, KV=2, HD=64, max_seq=256, pf_chunk=8)
            auto [ming_in, ming_out] = make_kv_io(4u, 1u, 1u, 896u, 2u, 256u, 64u, true);
            voice_qnn::KvSpec ming_spec;
            assert(voice_qnn::infer_kv_spec(ming_in, ming_out, 1u, 64u, 4096u, &ming_spec, &err));
            assert(ming_spec.layers == 4u && ming_spec.has_rope && ming_spec.hidden_dim == 896u &&
                   ming_spec.kv_heads == 2u && ming_spec.head_dim == 64u && ming_spec.max_seq == 256u);

            auto [ming_pf_in, ming_pf_out] = make_kv_io(4u, 1u, 8u, 896u, 2u, 256u, 64u, true);
            voice_qnn::KvSpec ming_pf_spec;
            assert(voice_qnn::infer_kv_spec(ming_pf_in, ming_pf_out, 1u, 64u, 4096u, &ming_pf_spec, &err));
            assert(ming_pf_spec.seq_len == 8u);
            assert(voice_qnn::kv_sibling_compatible(ming_spec, ming_pf_spec, true, 1u));

            // Sibling mismatch checks
            auto bad_sib = ming_pf_spec;
            bad_sib.hidden_dim = 1024u;
            assert(!voice_qnn::kv_sibling_compatible(ming_spec, bad_sib, true, 1u));
            bad_sib = ming_pf_spec;
            bad_sib.kv_heads = 4u;
            assert(!voice_qnn::kv_sibling_compatible(ming_spec, bad_sib, true, 1u));
            bad_sib = ming_pf_spec;
            bad_sib.head_dim = 128u;
            assert(!voice_qnn::kv_sibling_compatible(ming_spec, bad_sib, true, 1u));
            bad_sib = ming_pf_spec;
            bad_sib.max_seq = 512u;
            assert(!voice_qnn::kv_sibling_compatible(ming_spec, bad_sib, true, 1u));
            bad_sib = ming_pf_spec;
            bad_sib.layers = 6u;
            assert(!voice_qnn::kv_sibling_compatible(ming_spec, bad_sib, true, 1u));
            bad_sib = ming_pf_spec;
            bad_sib.has_rope = false;
            assert(!voice_qnn::kv_sibling_compatible(ming_spec, bad_sib, true, 1u));

            // Negative infer_kv_spec cases
            voice_qnn::KvSpec kv_bad;
            // Only cos_t without sin_t
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, true);
                ins.erase(ins.begin() + 3);  // remove sin_t
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
            }
            // Gap in k_in indices (k_in_0, k_in_2)
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, false);
                ins[4].name = "k_in_2";
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
            }
            // Missing v_out_1 (replaced by duplicate v_out_0)
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, false);
                outs[4].name = "v_out_0";
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
            }
            // Wrong attn_mask last dim
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, false);
                ins[1].shape[3] = 128;  // should be 129
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
            }
            // Wrong x_out hidden dim
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, false);
                outs[0].shape[2] = 256;
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
            }
            // max_seq out of [min_max_seq, max_max_seq]
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 32u, 64u, false);
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
                auto [ins2, outs2] = make_kv_io(2u, 1u, 1u, 128u, 2u, 8192u, 64u, false);
                assert(!voice_qnn::infer_kv_spec(ins2, outs2, 1u, 64u, 4096u, &kv_bad, &err));
            }
            // Wrong expected_batch
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, false);
                assert(!voice_qnn::infer_kv_spec(ins, outs, 4u, 64u, 4096u, &kv_bad, &err));
            }
            // Non-float32 k_in_0 / non-tensor x_in
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, false);
                ins[2].is_float32 = false;
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
                ins[2].is_float32 = true;
                ins[0].is_tensor = false;
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
            }
            // Extra unexpected input / duplicate k_in_0
            {
                auto [ins, outs] = make_kv_io(2u, 1u, 1u, 128u, 2u, 128u, 64u, false);
                ins.push_back(td("extra", {1, 1}));
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
                ins.pop_back();
                ins[4].name = "k_in_0";
                assert(!voice_qnn::infer_kv_spec(ins, outs, 1u, 64u, 4096u, &kv_bad, &err));
            }
        }

        // RecurrentStateful reflection & sibling compatibility
        {
            auto td16 = [](const char* name, std::vector<int64_t> shape) {
                voice_qnn::TensorDesc d;
                d.name = name;
                d.is_tensor = true;
                d.is_float32 = false;
                d.is_float16 = true;
                d.shape = std::move(shape);
                return d;
            };
            auto make_rec = [&](int64_t n, int64_t cap) {
                std::vector<voice_qnn::TensorDesc> ins = {
                    td("hidden_in", {n, 2048}),
                    td("ctrl_in", {n, 512}),
                    td16("gdn_in", {6576, 128}),
                    td16("k_in", {2, cap, 256}),
                    td16("v_in", {2, cap, 256}),
                };
                std::vector<voice_qnn::TensorDesc> outs = {
                    td("hidden_out", {n, 2048}),
                    td16("gdn_out", {6576, 128}),
                    td16("k_new", {2, n, 256}),
                    td16("v_new", {2, n, 256}),
                };
                return std::make_pair(std::move(ins), std::move(outs));
            };
            auto [in1, out1] = make_rec(1, 328);
            auto [in16, out16] = make_rec(16, 328);
            assert(voice_qnn::classify_exec_mode(in1) == voice_qnn::ExecMode::RecurrentStateful);
            voice_qnn::RecurrentSpec s1{}, s16{}, s_bad{};
            std::string rerr;
            assert(voice_qnn::infer_recurrent_spec(in1, out1, &s1, &rerr));
            assert(voice_qnn::infer_recurrent_spec(in16, out16, &s16, &rerr));
            assert(s1.seq_len == 1u && s1.max_seq == 328u && s1.gdn_rows == 6576u);
            assert(voice_qnn::recurrent_sibling_compatible(s1, s16));
            // Sibling must have seq_len > 1 and matching state dimensions.
            assert(!voice_qnn::recurrent_sibling_compatible(s1, s1));
            {
                auto s_same = s16;
                s_same.seq_len = s1.seq_len;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_same));
                auto s_h = s16; s_h.hidden_dim += 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_h));
                auto s_c = s16; s_c.ctrl_dim += 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_c));
                auto s_gr = s16; s_gr.gdn_rows += 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_gr));
                auto s_gc = s16; s_gc.gdn_cols += 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_gc));
                auto s_kv = s16; s_kv.kv_heads += 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_kv));
                auto s_ms = s16; s_ms.max_seq += 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_ms));
                auto s_hd = s16; s_hd.head_dim += 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_hd));
            }
            // Wrong dtype on gdn_in must fail
            {
                auto bad = in1;
                bad[2].is_float16 = false;
                bad[2].is_float32 = true;
                assert(!voice_qnn::infer_recurrent_spec(bad, out1, &s_bad, &rerr));
            }
            // Missing required tensor name, wrong count, non-tensor, or shape mismatch must fail
            {
                auto bad_in = in1;
                bad_in[0].name = "wrong_name";
                assert(!voice_qnn::infer_recurrent_spec(bad_in, out1, &s_bad, &rerr));
                auto extra_in = in1;
                extra_in.push_back(td("extra", {1, 1}));
                assert(!voice_qnn::infer_recurrent_spec(extra_in, out1, &s_bad, &rerr));
                auto bad_nt = in1;
                bad_nt[1].is_tensor = false;
                assert(!voice_qnn::infer_recurrent_spec(bad_nt, out1, &s_bad, &rerr));
                auto bad_sh = out1;
                bad_sh[2].shape = {2, 2, 256};
                assert(!voice_qnn::infer_recurrent_spec(in1, bad_sh, &s_bad, &rerr));
                auto bad_cap = make_rec(1, static_cast<int64_t>(voice_qnn::kRecurrentSeqPosMask) + 1);
                assert(!voice_qnn::infer_recurrent_spec(bad_cap.first, bad_cap.second, &s_bad, &rerr));
                auto partial_in = std::vector<voice_qnn::TensorDesc>{in1[0], in1[1], in1[2]};
                assert(voice_qnn::classify_exec_mode(partial_in) == voice_qnn::ExecMode::Stateless);
                // All-FP32 or non-tensor inputs sharing recurrent names must stay Stateless.
                auto fp32_named = std::vector<voice_qnn::TensorDesc>{
                    td("gdn_in", {4, 4}), td("k_in", {1, 4, 4}), td("v_in", {1, 4, 4})};
                assert(voice_qnn::classify_exec_mode(fp32_named) == voice_qnn::ExecMode::Stateless);
                auto non_tensor_fp16 = std::vector<voice_qnn::TensorDesc>{
                    td16("gdn_in", {4, 4}), td16("k_in", {1, 4, 4}), td16("v_in", {1, 4, 4})};
                non_tensor_fp16[0].is_tensor = false;
                assert(voice_qnn::classify_exec_mode(non_tensor_fp16) == voice_qnn::ExecMode::Stateless);
            }
            // seq_pos slot-packing helpers & strict contiguity contract
            {
                uint32_t packed = 0xDEADBEEFu;
                assert(voice_qnn::pack_recurrent_seq_pos(0u, 0u, &packed));
                assert(voice_qnn::recurrent_slot_id(packed) == 0u);
                assert(voice_qnn::recurrent_seq_pos(packed) == 0u);
                assert(voice_qnn::pack_recurrent_seq_pos(3u, 127u, &packed));
                assert(voice_qnn::recurrent_slot_id(packed) == 3u);
                assert(voice_qnn::recurrent_seq_pos(packed) == 127u);
                assert(voice_qnn::pack_recurrent_seq_pos(
                    static_cast<uint32_t>(voice_qnn::kRecurrentMaxSlots - 1u),
                    voice_qnn::kRecurrentSeqPosMask,
                    &packed));
                assert(voice_qnn::recurrent_slot_id(packed) == voice_qnn::kRecurrentMaxSlots - 1u);
                assert(voice_qnn::recurrent_seq_pos(packed) == voice_qnn::kRecurrentSeqPosMask);
                // Out-of-range slot_id, pos, or nullptr must fail without mutating out_packed.
                packed = 0x12345678u;
                assert(!voice_qnn::pack_recurrent_seq_pos(4u, 0u, &packed));
                assert(packed == 0x12345678u);
                assert(!voice_qnn::pack_recurrent_seq_pos(0u, voice_qnn::kRecurrentSeqPosMask + 1u, &packed));
                assert(packed == 0x12345678u);
                assert(!voice_qnn::pack_recurrent_seq_pos(0u, 0u, nullptr));
                // Strict contiguity: pos==0 resets; otherwise must equal valid_len exactly.
                assert(voice_qnn::recurrent_pos_contiguous(0u, 0u));
                assert(voice_qnn::recurrent_pos_contiguous(0u, 16u));
                assert(voice_qnn::recurrent_pos_contiguous(16u, 16u));
                assert(!voice_qnn::recurrent_pos_contiguous(1u, 0u));
                assert(!voice_qnn::recurrent_pos_contiguous(8u, 16u));
                assert(!voice_qnn::recurrent_pos_contiguous(17u, 16u));
            }
            // Optional outputs (4..6 outputs in any order), override pos check, and KvPairStateful
            {
                assert(voice_qnn::recurrent_pos_valid_with_override(0u, 16u, false));
                assert(!voice_qnn::recurrent_pos_valid_with_override(8u, 16u, false));
                assert(voice_qnn::recurrent_pos_valid_with_override(8u, 16u, true));
                assert(voice_qnn::recurrent_pos_valid_with_override(16u, 16u, true));
                assert(!voice_qnn::recurrent_pos_valid_with_override(17u, 16u, true));

                // Rewind KV tail zeroing & backup/restore across [kv_heads=2, max_seq=16, head_dim=4].
                {
                    constexpr size_t kHeads = 2u, kMaxSeq = 16u, kHeadDim = 4u;
                    constexpr size_t kKvElems = kHeads * kMaxSeq * kHeadDim;
                    auto fill_pattern = [&](uint16_t* k, uint16_t* v, uint32_t valid_len) {
                        for (size_t h = 0u; h < kHeads; ++h) {
                            for (size_t p = 0u; p < kMaxSeq; ++p) {
                                for (size_t d = 0u; d < kHeadDim; ++d) {
                                    const size_t idx = (h * kMaxSeq + p) * kHeadDim + d;
                                    if (p < valid_len) {
                                        k[idx] = static_cast<uint16_t>(0x1000u + h * 0x100u + p * 8u + d);
                                        v[idx] = static_cast<uint16_t>(0x2000u + h * 0x100u + p * 8u + d);
                                    } else {
                                        // Non-zero sentinel outside valid_len to prove untouched tail bound.
                                        k[idx] = 0x5A5Au;
                                        v[idx] = 0xA5A5u;
                                    }
                                }
                            }
                        }
                    };
                    auto assert_zeroed_range = [&](const uint16_t* k, const uint16_t* v, uint32_t pos, uint32_t valid_len) {
                        for (size_t h = 0u; h < kHeads; ++h) {
                            for (size_t p = 0u; p < kMaxSeq; ++p) {
                                for (size_t d = 0u; d < kHeadDim; ++d) {
                                    const size_t idx = (h * kMaxSeq + p) * kHeadDim + d;
                                    if (p < pos) {
                                        assert(k[idx] == static_cast<uint16_t>(0x1000u + h * 0x100u + p * 8u + d));
                                        assert(v[idx] == static_cast<uint16_t>(0x2000u + h * 0x100u + p * 8u + d));
                                    } else if (p < valid_len) {
                                        assert(k[idx] == 0u && v[idx] == 0u);
                                    } else {
                                        assert(k[idx] == 0x5A5Au && v[idx] == 0xA5A5u);
                                    }
                                }
                            }
                        }
                    };

                    // CPU-vector path: pos=0, mid pos=5, last pos=11
                    for (uint32_t pos : {0u, 5u, 11u}) {
                        std::vector<uint16_t> k_vec(kKvElems), v_vec(kKvElems);
                        fill_pattern(k_vec.data(), v_vec.data(), 12u);
                        assert(voice_qnn::zero_recurrent_kv_tail_u16(
                            k_vec.data(), v_vec.data(), kHeads, kMaxSeq, kHeadDim, pos, 12u));
                        assert_zeroed_range(k_vec.data(), v_vec.data(), pos, 12u);
                    }

                    // Simulated raw shared-memory allocation path with save -> zero -> restore round-trip.
                    uint16_t* k_raw = static_cast<uint16_t*>(std::malloc(kKvElems * sizeof(uint16_t)));
                    uint16_t* v_raw = static_cast<uint16_t*>(std::malloc(kKvElems * sizeof(uint16_t)));
                    assert(k_raw != nullptr && v_raw != nullptr);
                    fill_pattern(k_raw, v_raw, 12u);
                    std::vector<uint16_t> k_orig(k_raw, k_raw + kKvElems);
                    std::vector<uint16_t> v_orig(v_raw, v_raw + kKvElems);
                    std::vector<uint16_t> k_bak, v_bak;
                    assert(voice_qnn::save_and_zero_recurrent_kv_tail_u16(
                        k_raw, v_raw, &k_bak, &v_bak, kHeads, kMaxSeq, kHeadDim, 4u, 12u));
                    assert_zeroed_range(k_raw, v_raw, 4u, 12u);
                    voice_qnn::restore_recurrent_kv_tail_u16(
                        k_raw, v_raw, k_bak.data(), v_bak.data(), kHeads, kMaxSeq, kHeadDim, 4u, 12u);
                    assert(std::memcmp(k_raw, k_orig.data(), kKvElems * sizeof(uint16_t)) == 0);
                    assert(std::memcmp(v_raw, v_orig.data(), kKvElems * sizeof(uint16_t)) == 0);
                    std::free(k_raw);
                    std::free(v_raw);

                    // Invalid arguments rejected safely without mutating buffers.
                    std::vector<uint16_t> k_bad(kKvElems, 0x3333u), v_bad(kKvElems, 0x4444u);
                    assert(!voice_qnn::zero_recurrent_kv_tail_u16(k_bad.data(), v_bad.data(), kHeads, kMaxSeq, kHeadDim, 12u, 12u));
                    assert(!voice_qnn::zero_recurrent_kv_tail_u16(k_bad.data(), v_bad.data(), kHeads, kMaxSeq, kHeadDim, 13u, 12u));
                    assert(!voice_qnn::zero_recurrent_kv_tail_u16(k_bad.data(), v_bad.data(), kHeads, kMaxSeq, kHeadDim, 4u, 17u));
                    assert(!voice_qnn::zero_recurrent_kv_tail_u16(nullptr, v_bad.data(), kHeads, kMaxSeq, kHeadDim, 4u, 12u));
                    assert(!voice_qnn::zero_recurrent_kv_tail_u16(k_bad.data(), nullptr, kHeads, kMaxSeq, kHeadDim, 4u, 12u));
                    assert(!voice_qnn::zero_recurrent_kv_tail_u16(k_bad.data(), v_bad.data(), 0u, kMaxSeq, kHeadDim, 4u, 12u));
                    assert(!voice_qnn::zero_recurrent_kv_tail_u16(k_bad.data(), v_bad.data(), kHeads, kMaxSeq, 0u, 4u, 12u));
                    assert(k_bad[0] == 0x3333u && v_bad[0] == 0x4444u);
                }
                auto [in8, out8] = make_rec(8, 328);
                voice_qnn::RecurrentSpec s_tap{}, s_tr{}, s_both{}, s_err{};
                std::string oerr;
                auto o5_tap = out8; o5_tap.insert(o5_tap.begin(), td16("tap_out", {8, 64}));
                assert(voice_qnn::infer_recurrent_spec(in8, o5_tap, &s_tap, &oerr) &&
                       s_tap.has_tap_out && s_tap.tap_cols == 64u && !s_tap.has_gdn_trace &&
                       voice_qnn::recurrent_sibling_compatible(s1, s_tap));
                auto o5_tr = out8; o5_tr.push_back(td16("gdn_trace", {12, 32}));
                assert(voice_qnn::infer_recurrent_spec(in8, o5_tr, &s_tr, &oerr) &&
                       !s_tr.has_tap_out && s_tr.has_gdn_trace && s_tr.trace_rows == 12u && s_tr.trace_cols == 32u &&
                       voice_qnn::recurrent_sibling_compatible(s1, s_tr) &&
                       !voice_qnn::recurrent_sibling_compatible(s_tap, s_tr));
                auto o6 = out8; o6.insert(o6.begin(), td16("gdn_trace", {15, 64})); o6.push_back(td16("tap_out", {8, 128}));
                assert(voice_qnn::infer_recurrent_spec(in8, o6, &s_both, &oerr) &&
                       s_both.has_tap_out && s_both.tap_cols == 128u &&
                       s_both.has_gdn_trace && s_both.trace_rows == 15u && s_both.trace_cols == 64u &&
                       voice_qnn::recurrent_sibling_compatible(s1, s_both));
                auto bad_o = out8; bad_o.push_back(td16("bogus", {8, 64}));
                assert(!voice_qnn::infer_recurrent_spec(in8, bad_o, &s_err, &oerr));
                bad_o.back() = td16("tap_out", {4, 64});
                assert(!voice_qnn::infer_recurrent_spec(in8, bad_o, &s_err, &oerr));
                bad_o.back() = td("tap_out", {8, 64});
                assert(!voice_qnn::infer_recurrent_spec(in8, bad_o, &s_err, &oerr));
                bad_o = o5_tap; bad_o.push_back(td16("tap_out", {8, 64}));
                assert(!voice_qnn::infer_recurrent_spec(in8, bad_o, &s_err, &oerr));
                bad_o = o6; bad_o.push_back(td16("extra", {1, 1}));
                assert(!voice_qnn::infer_recurrent_spec(in8, bad_o, &s_err, &oerr));
                std::vector<voice_qnn::TensorDesc> kp_in{td("hidden_in", {7, 256}), td("ctrl_in", {7, 64}), td16("k_in", {3, 2, 128, 32}), td16("v_in", {3, 2, 128, 32})};
                std::vector<voice_qnn::TensorDesc> kp_out{td("hidden_out", {7, 256})};
                assert(voice_qnn::classify_exec_mode(kp_in) == voice_qnn::ExecMode::KvPairStateful);
                auto kp_g = kp_in; kp_g.push_back(td("gdn_in", {4, 4}));
                assert(voice_qnn::classify_exec_mode(kp_g) == voice_qnn::ExecMode::Stateless);
                auto kp_k0 = kp_in; kp_k0.push_back(td("k_in_0", {1, 2, 64, 32}));
                assert(voice_qnn::classify_exec_mode(kp_k0) == voice_qnn::ExecMode::KvStateful);
                voice_qnn::KvPairSpec kps{}; voice_qnn::KvPairAppendSpec aps{}; std::string kerr;
                assert(voice_qnn::infer_kv_pair_spec(kp_in, kp_out, &kps, &kerr) &&
                       kps.seq_len == 7u && kps.layers == 3u && kps.kv_heads == 2u && kps.max_seq == 128u && kps.head_dim == 32u);
                auto bk = kp_in; bk[2].is_float16 = false; bk[2].is_float32 = true;
                assert(!voice_qnn::infer_kv_pair_spec(bk, kp_out, &kps, &kerr));
                bk = kp_in; bk[3].shape[0] = 4;
                assert(!voice_qnn::infer_kv_pair_spec(bk, kp_out, &kps, &kerr));
                assert(!voice_qnn::infer_kv_pair_spec(kp_in, {td("hidden_out", {7, 128})}, &kps, &kerr));
                std::vector<voice_qnn::TensorDesc> app_in{td16("taps_in", {4, 512}), td("rope_in", {4, 32})};
                std::vector<voice_qnn::TensorDesc> app_out{td16("k_new", {3, 2, 4, 32}), td16("v_new", {3, 2, 4, 32})};
                assert(voice_qnn::infer_kv_pair_append_spec(kps, app_in, app_out, &aps, &kerr) &&
                       aps.seq_len == 4u && aps.taps_dim == 512u && aps.layers == 3u && aps.kv_heads == 2u && aps.head_dim == 32u);
                assert(!voice_qnn::infer_kv_pair_append_spec(kps, app_in, {td16("k_new", {2, 2, 4, 32}), td16("v_new", {2, 2, 4, 32})}, &aps, &kerr));
                assert(!voice_qnn::infer_kv_pair_append_spec(kps, app_in, {td16("k_new", {3, 4, 4, 32}), td16("v_new", {3, 4, 4, 32})}, &aps, &kerr));
                assert(!voice_qnn::infer_kv_pair_append_spec(kps, {td16("taps_in", {4, 512}), td("rope_in", {4, 16})}, app_out, &aps, &kerr));
                assert(!voice_qnn::infer_kv_pair_append_spec(kps, {td16("taps_in", {129, 512}), td("rope_in", {129, 32})}, {td16("k_new", {3, 2, 129, 32}), td16("v_new", {3, 2, 129, 32})}, &aps, &kerr));
                assert(!voice_qnn::infer_kv_pair_append_spec(kps, {td("taps_in", {4, 512}), td("rope_in", {4, 32})}, app_out, &aps, &kerr));
                int m1_o = 0, b4_o = 0; bool b4_stop = false;
                auto g = voice_qnn::open_shared_session_group(false, true,
                    [&](voice_qnn::SharedSessionRole r, bool share, bool stop, bool) -> std::unique_ptr<int> {
                        assert(share);
                        if (r == voice_qnn::SharedSessionRole::Primary) { ++m1_o; assert(!stop); }
                        else { assert(r == voice_qnn::SharedSessionRole::Batch4); ++b4_o; b4_stop = stop; }
                        return std::make_unique<int>(1);
                    }, [](const char*) {});
                assert(g.m1 && !g.pf16 && g.b4 && m1_o == 1 && b4_o == 1 && b4_stop);

                // R2 regression tests: FP16 overflow/finiteness, atomic rollback commit,
                // stateless alt dispatch (.pf16 + .v8), uint32/byte overflow, and n > cap.
                assert(voice_qnn::is_f16_finite_bits(0x0000u) && voice_qnn::is_f16_finite_bits(0x7BFFu) &&
                       voice_qnn::is_f16_finite_bits(0xFBFFu) &&
                       !voice_qnn::is_f16_finite_bits(0x7C00u) && !voice_qnn::is_f16_finite_bits(0xFC00u) &&
                       !voice_qnn::is_f16_finite_bits(0x7E00u));
                const float bad_f32[] = {65536.0f, -70000.0f,
                                         std::numeric_limits<float>::quiet_NaN(),
                                         std::numeric_limits<float>::infinity()};
                uint16_t f16_tmp[4]{};
                for (float v : bad_f32) {
                    assert(!voice_qnn::convert_f32_to_f16_checked(&v, f16_tmp, 1u));
                }
                const float ok_f32[4] = {0.0f, -0.0f, 65504.0f, -1.5e-5f};
                assert(voice_qnn::convert_f32_to_f16_checked(ok_f32, f16_tmp, 4u) &&
                       voice_qnn::all_f16_finite(f16_tmp, 4u));
                // Exhaustive boundary & tail-length checks for NEON/scalar FP16 conversion & finiteness.
                {
                    constexpr float kMinSub = 5.960464477539063e-8f; // 2^-24
                    const float edge_ok[19] = {
                        0.0f, -0.0f, 65504.0f, -65504.0f,
                        std::nextafter(65520.0f, 0.0f), std::nextafter(-65520.0f, 0.0f),
                        1.0f + 1.0f / 4096.0f, 1.0f + 3.0f / 4096.0f, 1.0f + 5.0f / 4096.0f,
                        0.5f * kMinSub, -0.5f * kMinSub, kMinSub, 1.5f * kMinSub,
                        2.5f * kMinSub, 3.5f * kMinSub, 1023.5f * kMinSub,
                        std::numeric_limits<float>::min(), -std::numeric_limits<float>::min(),
                        -1.5e-5f,
                    };
                    for (size_t len = 0u; len <= 19u; ++len) {
                        uint16_t got[19]{};
                        assert(voice_qnn::convert_f32_to_f16_checked(edge_ok, got, len));
                        assert(voice_qnn::all_f16_finite(got, len));
                        for (size_t i = 0u; i < len; ++i) {
                            assert(got[i] == voice_qnn::f32_to_f16_bits(edge_ok[i]));
                        }
                    }
                    const float edge_bad[6] = {
                        65520.0f, -65520.0f, 65536.0f,
                        std::numeric_limits<float>::infinity(),
                        -std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN(),
                    };
                    for (float bv : edge_bad) {
                        for (size_t pos : {0u, 3u, 4u, 7u, 8u, 15u, 16u}) {
                            float arr[17]{};
                            arr[pos] = bv;
                            uint16_t out[17]{};
                            assert(!voice_qnn::convert_f32_to_f16_checked(arr, out, 17u));
                        }
                    }
                    for (uint16_t bh : {uint16_t{0x7C00u}, uint16_t{0xFC00u}, uint16_t{0x7E00u}, uint16_t{0x7C01u}}) {
                        for (size_t pos : {0u, 7u, 8u, 15u, 16u}) {
                            uint16_t arr[17]{};
                            arr[pos] = bh;
                            assert(!voice_qnn::all_f16_finite(arr, 17u));
                        }
                    }
                }

                // Failed rollback override preserves live (parity, valid_len); retry succeeds.
                int parity = 1;
                uint32_t vlen = 16u;
                uint16_t ok4[4] = {0x3C00u, 0x3C00u, 0x3C00u, 0x3C00u};
                uint16_t inf4[4] = {0x3C00u, 0x7C00u, 0x3C00u, 0x3C00u};
                assert(!voice_qnn::try_commit_recurrent_step(
                    &parity, &vlen, 8u, 8u, 0, inf4, 4u, ok4, ok4, 4u, ok4, 4u, ok4, 4u));
                assert(parity == 1 && vlen == 16u);
                assert(!voice_qnn::try_commit_recurrent_step(
                    &parity, &vlen, 8u, 8u, 0, ok4, 4u, ok4, inf4, 4u, ok4, 4u, ok4, 4u));
                assert(parity == 1 && vlen == 16u);
                assert(!voice_qnn::try_commit_recurrent_step(
                    &parity, &vlen, 8u, 8u, 0, ok4, 4u, ok4, ok4, 4u, inf4, 4u, ok4, 4u));
                assert(parity == 1 && vlen == 16u);
                assert(!voice_qnn::try_commit_recurrent_step(
                    &parity, &vlen, 8u, 8u, 0, ok4, 4u, ok4, ok4, 4u, ok4, 4u, inf4, 4u));
                assert(parity == 1 && vlen == 16u);
                // Retry the rollback itself at pos=8 with finite outputs -> succeeds and flips parity/valid_len.
                assert(voice_qnn::recurrent_pos_valid_with_override(8u, vlen, true) &&
                       voice_qnn::try_commit_recurrent_step(
                           &parity, &vlen, 8u, 8u, 0, ok4, 4u, ok4, ok4, 4u, ok4, 4u, ok4, 4u));
                assert(parity == 0 && vlen == 16u);
                assert(voice_qnn::recurrent_pos_valid_with_override(vlen, vlen, false) &&
                       voice_qnn::try_commit_recurrent_step(
                           &parity, &vlen, 16u, 8u, 1, ok4, 4u, ok4, ok4, 4u, ok4, 4u, ok4, 4u));
                assert(parity == 1 && vlen == 24u);

                // KvPairStateful append rejects non-finite k_new/v_new without mutating valid_len.
                uint32_t kp_vlen = 12u;
                assert(!voice_qnn::try_commit_kv_pair_append_step(&kp_vlen, 12u, 4u, inf4, ok4, 4u));
                assert(kp_vlen == 12u);
                assert(!voice_qnn::try_commit_kv_pair_append_step(&kp_vlen, 12u, 4u, ok4, inf4, 4u));
                assert(kp_vlen == 12u);
                assert(voice_qnn::try_commit_kv_pair_append_step(&kp_vlen, 12u, 4u, ok4, ok4, 4u));
                assert(kp_vlen == 16u);

                // Stateless alt dispatch across primary (n=1), .pf16 (n=16), and .v8 (n=8).
                voice_qnn::StatelessPlan sp1, sp16, sp8;
                assert(voice_qnn::build_stateless_plan({td("x", {1, 8})}, {td("y", {1, 4})}, 4u, &sp1, &kerr));
                assert(voice_qnn::build_stateless_plan({td("x", {16, 8})}, {td("y", {16, 4})}, 4u, &sp16, &kerr));
                assert(voice_qnn::build_stateless_plan({td("x", {8, 8})}, {td("y", {8, 4})}, 4u, &sp8, &kerr));
                const voice_qnn::StatelessPlan* plans[3] = {&sp1, &sp16, &sp8};
                float buf = 0.0f;
                uint32_t imap[1]{}, omap[1]{};
                size_t icopy[1]{}, ocopy[1]{};
                VoiceTensorIn ti1 = make_in("x", &buf, {1, 8}), ti8 = make_in("x", &buf, {8, 8}), ti16 = make_in("x", &buf, {16, 8}), ti3 = make_in("x", &buf, {3, 8});
                VoiceTensorOut to1 = make_out("y", &buf, {1, 4}), to8 = make_out("y", &buf, {8, 4}), to16 = make_out("y", &buf, {16, 4}), to3 = make_out("y", &buf, {3, 4});
                assert(voice_qnn::select_stateless_plan_index(plans, 3u, 1u, &ti1, 1u, &to1, 1u, imap, omap, icopy, ocopy, &kerr) == 0u);
                assert(voice_qnn::select_stateless_plan_index(plans, 3u, 1u, &ti16, 1u, &to16, 1u, imap, omap, icopy, ocopy, &kerr) == 1u);
                assert(voice_qnn::select_stateless_plan_index(plans, 3u, 1u, &ti8, 1u, &to8, 1u, imap, omap, icopy, ocopy, &kerr) == 2u);
                assert(voice_qnn::select_stateless_plan_index(plans, 3u, 1u, &ti3, 1u, &to3, 1u, imap, omap, icopy, ocopy, &kerr) == 3u);

                // Output-pointer and KvPairStateful dispatch contract.
                assert(voice_qnn::outputs_arg_valid(nullptr, 0u));
                assert(!voice_qnn::outputs_arg_valid(nullptr, 1u));
                assert(voice_qnn::kv_pair_outputs_valid(true, nullptr, 0u));
                assert(!voice_qnn::kv_pair_outputs_valid(true, &to1, 1u));
                assert(!voice_qnn::kv_pair_outputs_valid(false, nullptr, 0u));
                assert(!voice_qnn::kv_pair_outputs_valid(false, nullptr, 1u));
                assert(voice_qnn::kv_pair_outputs_valid(false, &to1, 1u));

                // uint32_t dim cap, true byte-mul overflow, and n > cap guards.
                size_t tmp_sz = 0u;
                const int64_t u32_max = static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
                assert(!voice_qnn::checked_shape_numel({u32_max + 1, 1}, &tmp_sz));
                assert(voice_qnn::checked_shape_numel({u32_max, u32_max}, &tmp_sz));
                assert(!voice_qnn::checked_shape_bytes({u32_max, u32_max}, sizeof(float), &tmp_sz));
                auto [in_nc, out_nc] = make_rec(9, 8);
                assert(!voice_qnn::infer_recurrent_spec(in_nc, out_nc, &s_err, &kerr));
                auto s_gt_cap = s16; s_gt_cap.seq_len = s1.max_seq + 1u;
                assert(!voice_qnn::recurrent_sibling_compatible(s1, s_gt_cap));
                std::vector<voice_qnn::TensorDesc> kp_over_in{td("hidden_in", {9, 16}), td("ctrl_in", {9, 8}), td16("k_in", {2, 2, 8, 8}), td16("v_in", {2, 2, 8, 8})};
                assert(!voice_qnn::infer_kv_pair_spec(kp_over_in, {td("hidden_out", {9, 16})}, &kps, &kerr));
            }
            // Strong exception safety on 4-buffer recurrent slot init & clean retry
            {
                struct MockBuf {
                    uint16_t* ptr = nullptr;
                    size_t count = 0u;
                    std::vector<uint16_t> storage;
                    void assign(size_t n, bool fail) {
                        release();
                        if (fail) throw std::bad_alloc();
                        storage.assign(n, 0u);
                        ptr = storage.data();
                        count = n;
                    }
                    void release() {
                        storage.clear();
                        ptr = nullptr;
                        count = 0u;
                    }
                };
                struct MockSlot {
                    MockBuf bufs[4];
                    bool ready = false;
                    void release() {
                        for (auto& b : bufs) b.release();
                        ready = false;
                    }
                } slot;
                auto attempt = [&](int fail_idx) {
                    voice_qnn::init_recurrent_slot_strong(
                        &slot.ready,
                        [&]() {
                            for (int i = 0; i < 4; ++i) {
                                slot.bufs[i].assign(8u, i == fail_idx);
                            }
                        },
                        [&]() { slot.release(); });
                };
                bool caught = false;
                try {
                    attempt(2);  // fails on 3rd buffer after 2 succeeded
                } catch (const std::bad_alloc&) {
                    caught = true;
                }
                assert(caught && !slot.ready);
                for (int i = 0; i < 4; ++i) {
                    assert(slot.bufs[i].ptr == nullptr && slot.bufs[i].count == 0u);
                }
                // Retry succeeds cleanly with all 4 buffers non-null.
                attempt(-1);
                assert(slot.ready);
                for (int i = 0; i < 4; ++i) {
                    assert(slot.bufs[i].ptr != nullptr && slot.bufs[i].count == 8u);
                }
            }
            // ORT 1.29 ep_context_model_graph_map semantics for open_shared_session_group
            {
                using Role = voice_qnn::SharedSessionRole;
                struct FakeSess { Role role; bool htp; };
                struct Faults {
                    bool m1_pre_s = false, m1_pre_c = false;
                    bool pf_pre_s = false, pf_post_s = false, pf_post_c = false;
                    bool b4_pre_s = false, b4_post_s = false;
                };
                auto run_case = [&](bool has_pf, bool has_b4, Faults fl, std::vector<std::string>* gmap,
                                    int* m1_opens, int* warnings, bool* last_b4_stop) {
                    auto has_g = [&](const std::string& k) {
                        return std::find(gmap->begin(), gmap->end(), k) != gmap->end();
                    };
                    auto reg_g = [&](const std::string& k) {
                        if (has_g(k)) throw std::runtime_error("dup graph " + k);
                        gmap->push_back(k);
                    };
                    auto pop_g = [&](const std::string& k) {
                        auto it = std::find(gmap->begin(), gmap->end(), k);
                        if (it == gmap->end()) throw std::runtime_error("missing graph " + k);
                        gmap->erase(it);
                    };
                    return voice_qnn::open_shared_session_group(
                        has_pf, has_b4,
                        [&](Role r, bool share, bool stop, bool htp) -> std::unique_ptr<FakeSess> {
                            if (r == Role::Primary) {
                                ++(*m1_opens);
                                if ((htp && fl.m1_pre_s) || (!htp && fl.m1_pre_c))
                                    throw std::runtime_error("QnnHtpShared m1 pre");
                                if (share) { reg_g("pf"); if (has_b4) reg_g("b4"); }
                            } else if (r == Role::Prefill) {
                                if (htp && fl.pf_pre_s) throw std::runtime_error("QnnHtpShared pf pre");
                                pop_g("pf");
                                if ((htp && fl.pf_post_s) || (!htp && fl.pf_post_c))
                                    throw std::runtime_error("QnnHtpShared pf post");
                            } else {
                                if (stop) *last_b4_stop = true;  // stop_share does NOT clear unconsumed graphs
                                if (htp && fl.b4_pre_s) throw std::runtime_error("QnnHtpShared b4 pre");
                                pop_g("b4");
                                if (htp && fl.b4_post_s) throw std::runtime_error("QnnHtpShared b4 post");
                            }
                            return std::make_unique<FakeSess>(FakeSess{r, htp});
                        },
                        [&](const char*) { ++(*warnings); });
                };
                // 1. Normal (m1, pf16, b4) + consecutive 2nd open
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    auto g1 = run_case(true, true, {}, &gm, &m1, &w, &b4s);
                    assert(g1.m1 && g1.pf16 && g1.b4 && g1.htp_shared_enabled && m1 == 1 && w == 0 && b4s && gm.empty());
                    auto g2 = run_case(true, true, {}, &gm, &m1, &w, &b4s);
                    assert(g2.m1 && g2.pf16 && g2.b4 && g2.htp_shared_enabled && m1 == 2 && gm.empty());
                }
                // 2. Standalone m1 htp_shared=true fails -> fallback false
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    auto g = run_case(false, false, Faults{true}, &gm, &m1, &w, &b4s);
                    assert(g.m1 && !g.pf16 && !g.b4 && !g.htp_shared_enabled && !g.m1->htp && m1 == 2 && w == 0);
                }
                // 3. m1 fails before register (shared) -> full group false + 2nd open
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    auto g = run_case(true, true, Faults{true}, &gm, &m1, &w, &b4s);
                    assert(g.m1 && g.pf16 && g.b4 && !g.htp_shared_enabled && !g.m1->htp && m1 == 2 && w == 0 && gm.empty());
                    auto g2 = run_case(true, true, {}, &gm, &m1, &w, &b4s);
                    assert(g2.m1 && g2.pf16 && g2.b4 && gm.empty());
                }
                // 4. pf16 fails before consume (shared) -> retry pf16(false)+b4(false) + 2nd open
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    Faults fl; fl.pf_pre_s = true;
                    auto g = run_case(true, true, fl, &gm, &m1, &w, &b4s);
                    assert(g.m1 && g.pf16 && g.b4 && !g.htp_shared_enabled && !g.pf16->htp && !g.b4->htp && m1 == 1 && w == 0 && gm.empty());
                    auto g2 = run_case(true, true, {}, &gm, &m1, &w, &b4s);
                    assert(g2.m1 && g2.pf16 && g2.b4 && gm.empty());
                }
                // 5. pf16 fails after consume / both fail -> no m1 reopen, b4 still runs w/ stop_share=true
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    Faults fl; fl.pf_post_s = true; fl.pf_post_c = true;
                    auto g = run_case(true, true, fl, &gm, &m1, &w, &b4s);
                    assert(g.m1 && !g.pf16 && g.b4 && !g.htp_shared_enabled && m1 == 1 && w == 1 && b4s && gm.empty());
                }
                // 6. b4 fails before consume (shared) -> retry b4(false) + 2nd open
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    Faults fl; fl.b4_pre_s = true;
                    auto g = run_case(true, true, fl, &gm, &m1, &w, &b4s);
                    assert(g.m1 && g.pf16 && g.b4 && !g.htp_shared_enabled && !g.b4->htp && m1 == 1 && w == 0 && gm.empty());
                    auto g2 = run_case(true, true, {}, &gm, &m1, &w, &b4s);
                    assert(g2.m1 && g2.pf16 && g2.b4 && gm.empty());
                }
                // 7. b4 fails after consume -> no m1 reopen, keep m1+pf16 + 2nd open
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    Faults fl; fl.b4_post_s = true;
                    auto g = run_case(true, true, fl, &gm, &m1, &w, &b4s);
                    assert(g.m1 && g.pf16 && !g.b4 && !g.htp_shared_enabled && m1 == 1 && w == 1 && gm.empty());
                    auto g2 = run_case(true, true, {}, &gm, &m1, &w, &b4s);
                    assert(g2.m1 && g2.pf16 && g2.b4 && gm.empty());
                }
                // 8. m1 fails twice -> throws, graph map untouched
                {
                    std::vector<std::string> gm; int m1 = 0, w = 0; bool b4s = false;
                    Faults fl; fl.m1_pre_s = true; fl.m1_pre_c = true;
                    bool threw = false;
                    try { (void)run_case(true, true, fl, &gm, &m1, &w, &b4s); }
                    catch (const std::runtime_error&) { threw = true; }
                    assert(threw && m1 == 2 && gm.empty());
                }
            }
        }
    }

    // 9. Process-local VerifiedSha256Cache + racy-stat protection
    {
        constexpr int64_t kNsPerSec = 1000000000LL;
        constexpr int64_t kGuardNs = 2LL * kNsPerSec;
        auto stat_max_ns = [&](const std::string& p) -> int64_t {
            struct stat st {};
            assert(::lstat(p.c_str(), &st) == 0);
            const auto key = voice_qnn::make_file_stat_key(st);
            const int64_t m_ns = key.mtim_sec * kNsPerSec + key.mtim_nsec;
            const int64_t c_ns = key.ctim_sec * kNsPerSec + key.ctim_nsec;
            return std::max(m_ns, c_ns);
        };
        auto overwrite_in_place = [&](const std::string& p, const std::string& body) {
            const int fd = ::open(p.c_str(), O_WRONLY);
            assert(fd >= 0);
            assert(::lseek(fd, 0, SEEK_SET) == 0);
            const ssize_t wrote = ::write(fd, body.data(), body.size());
            assert(wrote == static_cast<ssize_t>(body.size()));
            assert(::close(fd) == 0);
        };

        const std::string sc_dir = tmp + "/sha_stat_cache";
        assert(::mkdir(sc_dir.c_str(), 0755) == 0);
        voice_qnn::clear_verified_sha256_cache();

        // 9a. Stable file (> 2s old): 1st miss, 2nd hit, exact digest; boundary & rollback bypass.
        const std::string stable_p = sc_dir + "/stable.bin";
        write_file(stable_p, "STABLE_MODEL_BYTES_V1");
        const std::string expected_v1 = voice_qnn::sha256_file_hex(stable_p);
        assert(expected_v1.size() == 64u);
        const int64_t t_stable = stat_max_ns(stable_p);

        bool hit = true;
        // Clock rollback -> must bypass cache and not populate.
        assert(voice_qnn::sha256_file_hex_cached(stable_p, &hit, kGuardNs, t_stable - 1000LL) == expected_v1);
        assert(!hit);
        // Just below 2s guard (1,999,999,999 ns) -> must bypass cache and not populate.
        assert(voice_qnn::sha256_file_hex_cached(stable_p, &hit, kGuardNs, t_stable + kGuardNs - 1LL) == expected_v1);
        assert(!hit);
        // Exactly at 2s guard -> miss (populates cache).
        assert(voice_qnn::sha256_file_hex_cached(stable_p, &hit, kGuardNs, t_stable + kGuardNs) == expected_v1);
        assert(!hit);
        // Subsequent call at stable timestamp -> HIT with identical digest.
        assert(voice_qnn::sha256_file_hex_cached(stable_p, &hit, kGuardNs, t_stable + kGuardNs + 500LL) == expected_v1);
        assert(hit);
        // clear_verified_sha256_cache() forces miss again.
        voice_qnn::clear_verified_sha256_cache();
        assert(voice_qnn::sha256_file_hex_cached(stable_p, &hit, kGuardNs, t_stable + 10LL * kNsPerSec) == expected_v1);
        assert(!hit);
        assert(voice_qnn::sha256_file_hex_cached(stable_p, &hit, kGuardNs, t_stable + 10LL * kNsPerSec) == expected_v1);
        assert(hit);

        // 9b. Racy file (< 2s): same-size in-place overwrite MUST never cache & MUST detect tampering.
        const std::string racy_p = sc_dir + "/racy.bin";
        write_file(racy_p, "AAAA1111");
        const std::string racy_a = voice_qnn::sha256_file_hex(racy_p);
        const int64_t t_racy = stat_max_ns(racy_p);
        const int64_t racy_now = t_racy + 500000000LL;  // 0.5s < 2s
        assert(voice_qnn::sha256_file_hex_cached(racy_p, &hit, kGuardNs, racy_now) == racy_a);
        assert(!hit);
        assert(voice_qnn::sha256_file_hex_cached(racy_p, &hit, kGuardNs, racy_now) == racy_a);
        assert(!hit);
        overwrite_in_place(racy_p, "BBBB2222");
        const std::string racy_b = voice_qnn::sha256_file_hex(racy_p);
        assert(racy_b != racy_a);
        // Even if caller passes the exact same injected now_realtime_ns, racy file recomputes & catches change!
        assert(voice_qnn::sha256_file_hex_cached(racy_p, &hit, kGuardNs, racy_now) == racy_b);
        assert(!hit);

        // 9c. Stable cached file invalidated on size change, inode replacement, symlink swap, and deletion.
        const std::string inv_p = sc_dir + "/invalidate.bin";
        const std::string inv_target = sc_dir + "/symlink_target.bin";
        const std::string inv_new = sc_dir + "/replacement.bin";
        write_file(inv_p, "INV_PAYLOAD_01");
        const std::string inv_sha1 = voice_qnn::sha256_file_hex(inv_p);
        const int64_t inv_now_base = stat_max_ns(inv_p) + 10LL * kNsPerSec;
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_base) == inv_sha1);
        assert(!hit);
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_base) == inv_sha1);
        assert(hit);

        // c1: Size change (append 1 byte) -> MUST miss & return updated hash.
        write_file(inv_p, "INV_PAYLOAD_01X");
        const std::string inv_sha2 = voice_qnn::sha256_file_hex(inv_p);
        assert(inv_sha2 != inv_sha1);
        const int64_t inv_now_2 = stat_max_ns(inv_p) + 10LL * kNsPerSec;
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_2) == inv_sha2);
        assert(!hit);
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_2) == inv_sha2);
        assert(hit);

        // c2: Inode replacement (rename new file with identical bytes) -> MUST miss (different st_ino).
        write_file(inv_new, "INV_PAYLOAD_01X");
        assert(::rename(inv_new.c_str(), inv_p.c_str()) == 0);
        const int64_t inv_now_3 = stat_max_ns(inv_p) + 10LL * kNsPerSec;
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_3) == inv_sha2);
        assert(!hit);
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_3) == inv_sha2);
        assert(hit);

        // c3: Symlink swap -> MUST fail closed and evict cached entry.
        write_file(inv_target, "INV_PAYLOAD_01X");
        assert(::unlink(inv_p.c_str()) == 0);
        assert(::symlink(inv_target.c_str(), inv_p.c_str()) == 0);
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_3 + kGuardNs).empty());
        assert(!hit);
        assert(::unlink(inv_p.c_str()) == 0);

        // c4: Re-cache then delete -> MUST fail closed and never return stale digest.
        write_file(inv_p, "INV_PAYLOAD_DEL");
        const std::string inv_sha_del = voice_qnn::sha256_file_hex(inv_p);
        const int64_t inv_now_4 = stat_max_ns(inv_p) + 10LL * kNsPerSec;
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_4) == inv_sha_del);
        assert(!hit);
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_4) == inv_sha_del);
        assert(hit);
        assert(::unlink(inv_p.c_str()) == 0);
        assert(voice_qnn::sha256_file_hex_cached(inv_p, &hit, kGuardNs, inv_now_4 + kGuardNs).empty());
        assert(!hit);

        // c5: Capacity limit (512 entries) clears cleanly and evicts old entries while retaining new ones.
        voice_qnn::clear_verified_sha256_cache();
        std::string first_cap_p;
        std::string first_cap_sha;
        std::string last_cap_p;
        std::string last_cap_sha;
        int64_t cap_now = 0;
        for (size_t i = 0; i < voice_qnn::VerifiedSha256Cache::kMaxEntries; ++i) {
            const std::string cp = sc_dir + "/cap_" + std::to_string(i) + ".bin";
            const std::string body = "CAP_" + std::to_string(i);
            write_file(cp, body);
            if (i == 0) {
                first_cap_p = cp;
                first_cap_sha = voice_qnn::sha256_file_hex(cp);
                cap_now = stat_max_ns(cp) + int64_t{10} * kNsPerSec;
            }
            cap_now = std::max(cap_now, static_cast<int64_t>(stat_max_ns(cp) + int64_t{10} * kNsPerSec));
            assert(!voice_qnn::sha256_file_hex_cached(cp, &hit, kGuardNs, cap_now).empty());
            assert(!hit);
        }
        // Exactly at 512 entries, entry 0 MUST still hit.
        assert(voice_qnn::sha256_file_hex_cached(first_cap_p, &hit, kGuardNs, cap_now) == first_cap_sha);
        assert(hit);
        // 513th distinct entry triggers clear() and inserts itself.
        last_cap_p = sc_dir + "/cap_" + std::to_string(voice_qnn::VerifiedSha256Cache::kMaxEntries) + ".bin";
        write_file(last_cap_p, "CAP_OVERFLOW");
        last_cap_sha = voice_qnn::sha256_file_hex(last_cap_p);
        cap_now = std::max(cap_now, static_cast<int64_t>(stat_max_ns(last_cap_p) + int64_t{10} * kNsPerSec));
        assert(voice_qnn::sha256_file_hex_cached(last_cap_p, &hit, kGuardNs, cap_now) == last_cap_sha);
        assert(!hit);
        // New entry hits while evicted entry 0 misses.
        assert(voice_qnn::sha256_file_hex_cached(last_cap_p, &hit, kGuardNs, cap_now) == last_cap_sha);
        assert(hit);
        assert(voice_qnn::sha256_file_hex_cached(first_cap_p, &hit, kGuardNs, cap_now) == first_cap_sha);
        assert(!hit);

        // 9e. Clock rollback invalidates the ENTIRE cache (even entries cached at t1 < t_mid < t2).
        voice_qnn::clear_verified_sha256_cache();
        const std::string rb_a = sc_dir + "/rollback_a.bin";
        const std::string rb_b = sc_dir + "/rollback_b.bin";
        write_file(rb_a, "ROLLBACK_A_DATA");
        write_file(rb_b, "ROLLBACK_B_DATA");
        const std::string rb_a_sha = voice_qnn::sha256_file_hex(rb_a);
        const std::string rb_b_sha = voice_qnn::sha256_file_hex(rb_b);
        const int64_t rb_t1 = std::max(stat_max_ns(rb_a), stat_max_ns(rb_b)) + int64_t{10} * kNsPerSec;
        const int64_t rb_mid = rb_t1 + kNsPerSec;
        const int64_t rb_t2 = rb_t1 + int64_t{2} * kNsPerSec;
        // Cache rb_a at t1 and rb_b at t2 (> t1), confirm both hit at t2.
        assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_t1) == rb_a_sha && !hit);
        assert(voice_qnn::sha256_file_hex_cached(rb_b, &hit, kGuardNs, rb_t2) == rb_b_sha && !hit);
        assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_t2) == rb_a_sha && hit);
        assert(voice_qnn::sha256_file_hex_cached(rb_b, &hit, kGuardNs, rb_t2) == rb_b_sha && hit);
        // Roll back to rb_mid (t1 < rb_mid < t2): query rb_b first to trigger global rollback clear,
        // then query rb_a (whose cached_at_ns == t1 < rb_mid) to independently prove full-table clear!
        assert(voice_qnn::sha256_file_hex_cached(rb_b, &hit, kGuardNs, rb_mid) == rb_b_sha && !hit);
        assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_mid) == rb_a_sha && !hit);
        // Next stable calls at rb_mid hit again.
        assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_mid) == rb_a_sha && hit);
        assert(voice_qnn::sha256_file_hex_cached(rb_b, &hit, kGuardNs, rb_mid) == rb_b_sha && hit);
        // clear_verified_sha256_cache() resets last_observed_realtime_ns so a lower timestamp can cache cleanly.
        voice_qnn::clear_verified_sha256_cache();
        const int64_t rb_reset_t = rb_t1 - int64_t{5} * kNsPerSec;
        assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_reset_t) == rb_a_sha && !hit);
        assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_reset_t) == rb_a_sha && hit);

        // 9e2. Keyed erase (`erase_verified_sha256_if_matching`) & update_fd/post-fstat fail-closed assertions.
        {
            struct stat st_a {};
            voice_qnn::ScopedFd fd_a(voice_qnn::open_regular_nofollow(rb_a, &st_a));
            assert(fd_a.fd >= 0);
            const voice_qnn::FileStatKey real_key = voice_qnn::make_file_stat_key(st_a);
            voice_qnn::FileStatKey stale_key = real_key;
            stale_key.ino ^= 0x1u;

            // Mismatched key MUST NOT evict the live valid entry.
            voice_qnn::erase_verified_sha256_if_matching(rb_a, stale_key);
            assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_reset_t) == rb_a_sha && hit);
            // Matching key MUST evict the entry.
            voice_qnn::erase_verified_sha256_if_matching(rb_a, real_key);
            assert(voice_qnn::sha256_file_hex_cached(rb_a, &hit, kGuardNs, rb_reset_t) == rb_a_sha && !hit);

            // post_hash_fstat_matches: matches valid regular fd+key; rejects invalid fd, dir fd, and mismatched key.
            assert(voice_qnn::post_hash_fstat_matches(fd_a.fd, real_key));
            assert(!voice_qnn::post_hash_fstat_matches(-1, real_key));
            assert(!voice_qnn::post_hash_fstat_matches(fd_a.fd, stale_key));
            voice_qnn::ScopedFd dir_fd(::open(sc_dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
            assert(dir_fd.fd >= 0);
            assert(!voice_qnn::post_hash_fstat_matches(dir_fd.fd, real_key));

            // Sha256::update_fd: rejects invalid fd and write-only fd (EBADF).
            voice_qnn::Sha256 bad_h;
            assert(!bad_h.update_fd(-1));
            voice_qnn::ScopedFd wo_fd(::open(rb_a.c_str(), O_WRONLY | O_CLOEXEC));
            assert(wo_fd.fd >= 0);
            assert(!bad_h.update_fd(wo_fd.fd));
            // Directory path fails closed returning empty string.
            assert(voice_qnn::sha256_file_hex_cached(sc_dir, &hit, kGuardNs, rb_reset_t).empty());
            assert(!hit);
        }

        // 9f. Timestamp nanosecond conversion extreme overflow & invalid-input bounds.
        {
            const int64_t i64_max = std::numeric_limits<int64_t>::max();
            const int64_t i64_min = std::numeric_limits<int64_t>::min();
            assert(!voice_qnn::is_timestamp_stable_ns(i64_max, 0, i64_max, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(i64_max / kNsPerSec, kNsPerSec - 1, i64_max, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(-1, 0, 10LL * kNsPerSec, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(i64_min, 0, 10LL * kNsPerSec, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(10, -1, 20LL * kNsPerSec, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(10, kNsPerSec, 20LL * kNsPerSec, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(10, i64_max, 20LL * kNsPerSec, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(10, 0, -1, kGuardNs));
            assert(!voice_qnn::is_timestamp_stable_ns(10, 0, 20LL * kNsPerSec, -1));
            assert(!voice_qnn::is_timestamp_stable_ns(10, 500, 10LL * kNsPerSec + 500 + kGuardNs - 1, kGuardNs));
            assert(voice_qnn::is_timestamp_stable_ns(10, 500, 10LL * kNsPerSec + 500 + kGuardNs, kGuardNs));
        }

        // 9g. Multi-threaded concurrent verification, invalidation, and rollback safety.
        {
            voice_qnn::clear_verified_sha256_cache();
            const std::string mt_s0 = sc_dir + "/mt_stable_0.bin";
            const std::string mt_s1 = sc_dir + "/mt_stable_1.bin";
            const std::string mt_rw = sc_dir + "/mt_rw.bin";
            write_file(mt_s0, std::string(16384, 'M'));
            write_file(mt_s1, std::string(16384, 'T'));
            write_file(mt_rw, "MT_PAYLOAD_A");
            const std::string sha_s0 = voice_qnn::sha256_file_hex(mt_s0);
            const std::string sha_s1 = voice_qnn::sha256_file_hex(mt_s1);
            const std::string sha_rw_a = voice_qnn::sha256_file_hex(mt_rw);
            write_file(mt_rw, "MT_PAYLOAD_B");
            const std::string sha_rw_b = voice_qnn::sha256_file_hex(mt_rw);
            const int64_t mt_now = std::max({stat_max_ns(mt_s0), stat_max_ns(mt_s1), stat_max_ns(mt_rw)}) +
                                   int64_t{10} * kNsPerSec;

            std::atomic<bool> stop{false};
            std::atomic<bool> failed{false};
            std::vector<std::thread> workers;
            for (int t = 0; t < 4; ++t) {
                workers.emplace_back([&, t]() {
                    for (int i = 0; i < 150; ++i) {
                        bool thit = false;
                        const std::string& p = ((t + i) % 2 == 0) ? mt_s0 : mt_s1;
                        const std::string& exp = ((t + i) % 2 == 0) ? sha_s0 : sha_s1;
                        const std::string got = voice_qnn::sha256_file_hex_cached(p, &thit, kGuardNs, mt_now);
                        if (got != exp) {
                            failed.store(true);
                            return;
                        }
                    }
                });
            }
            workers.emplace_back([&]() {
                for (int i = 0; i < 100 && !stop.load(); ++i) {
                    if (i % 3 == 0) {
                        voice_qnn::clear_verified_sha256_cache();
                    } else if (i % 3 == 1) {
                        // Trigger clock rollback check against a smaller valid timestamp.
                        bool thit = false;
                        const std::string got =
                            voice_qnn::sha256_file_hex_cached(mt_s0, &thit, kGuardNs, mt_now - kNsPerSec);
                        if (got != sha_s0) {
                            failed.store(true);
                            return;
                        }
                    } else {
                        overwrite_in_place(mt_rw, (i % 2 == 0) ? "MT_PAYLOAD_A" : "MT_PAYLOAD_B");
                        bool thit = false;
                        const std::string got =
                            voice_qnn::sha256_file_hex_cached(mt_rw, &thit, kGuardNs, mt_now);
                        if (!got.empty() && got != sha_rw_a && got != sha_rw_b) {
                            failed.store(true);
                            return;
                        }
                    }
                }
            });
            for (auto& w : workers) {
                w.join();
            }
            stop.store(true);
            assert(!failed.load());
        }

        // 9d. verify_precompiled_bundle_manifest() hits cache on repeated stable calls
        //     and immediately fails when the artifact is tampered in place.
        const std::string mb_dir = tmp + "/manifest_stat_cache";
        assert(::mkdir(mb_dir.c_str(), 0755) == 0);
        const std::string mb_ctx = sg + ".ctx.onnx";
        const std::string mb_bin = sg + ".ctx_qnn.bin";
        const std::string mb_ctx_path = mb_dir + "/" + mb_ctx;
        const std::string mb_bin_path = mb_dir + "/" + mb_bin;
        write_file(mb_ctx_path, make_epctx_onnx(0, mb_bin));
        write_file(mb_bin_path, "STABLE_QNN_WEIGHT_BYTES_V79");
        const std::string mb_ctx_sha = voice_qnn::sha256_file_hex(mb_ctx_path);
        const std::string mb_bin_sha = voice_qnn::sha256_file_hex(mb_bin_path);
        const std::string mb_manifest =
            "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
            "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ","
            "\"subgraphs\":{\"" + sg + "\":{\"files\":{\"" + mb_ctx + "\":\"" + mb_ctx_sha + "\",\"" +
            mb_bin + "\":\"" + mb_bin_sha + "\"}}}}";
        write_file(mb_dir + "/accel_bundle_manifest.json", mb_manifest);

        // Wait past the real 2s CLOCK_REALTIME racy-stat guard window.
        std::this_thread::sleep_for(std::chrono::milliseconds(2100));
        voice_qnn::clear_verified_sha256_cache();

        assert(voice_qnn::verify_precompiled_bundle_manifest(
            mb_dir, fp, "qnn", "qnn:v79", sg, mb_ctx, "", &merr));
        assert(voice_qnn::sha256_file_hex_cached(mb_ctx_path, &hit) == mb_ctx_sha && hit);
        assert(voice_qnn::sha256_file_hex_cached(mb_bin_path, &hit) == mb_bin_sha && hit);
        // Repeated verification succeeds with warm cache.
        assert(voice_qnn::verify_precompiled_bundle_manifest(
            mb_dir, fp, "qnn", "qnn:v79", sg, mb_ctx, "", &merr));

        // Same-size in-place tamper MUST immediately fail verification.
        overwrite_in_place(mb_bin_path, "TAMPER_QNN_WEIGHT_BYTES_V79");
        assert(!voice_qnn::verify_precompiled_bundle_manifest(
            mb_dir, fp, "qnn", "qnn:v79", sg, mb_ctx, "", &merr));
        assert(merr.find("SHA-256 mismatch") != std::string::npos);
    }

    // 10. Standalone append session policy (`aux_shares_ep_context`, `kv_pair_append_uses_htp_shared`,
    //     & `open_standalone_session`).
    {
        static_assert(!voice_qnn::kv_pair_append_uses_htp_shared(),
                      "kv_pair append must use uniform CPU I/O to avoid ORT 1.29 mixed-buffer corruption");
        assert(!voice_qnn::kv_pair_append_uses_htp_shared());
        assert(!voice_qnn::aux_shares_ep_context(/*aux_is_v8=*/false, /*aux_is_append=*/true));
        assert(!voice_qnn::aux_shares_ep_context(/*aux_is_v8=*/true, /*aux_is_append=*/true));
        assert(voice_qnn::aux_shares_ep_context(/*aux_is_v8=*/true, /*aux_is_append=*/false));
        assert(!voice_qnn::aux_shares_ep_context(/*aux_is_v8=*/false, /*aux_is_append=*/false));

        struct DummySess { bool htp_shared; };
        // 10a. Normal standalone open keeps htp_shared=true and emits no warnings.
        {
            bool htp = false; int warns = 0; int calls = 0;
            auto s = voice_qnn::open_standalone_session(
                [&](bool use_htp) -> std::unique_ptr<DummySess> {
                    ++calls;
                    return std::make_unique<DummySess>(DummySess{use_htp});
                },
                &htp,
                [&](const char*) { ++warns; });
            assert(s != nullptr && s->htp_shared && htp && calls == 1 && warns == 0);
        }
        // 10b. Fallback from htp_shared=true -> false succeeds without touching primary state.
        {
            bool primary_htp_untouched = true;
            bool append_htp = true; int warns = 0; int calls = 0;
            auto s = voice_qnn::open_standalone_session(
                [&](bool use_htp) -> std::unique_ptr<DummySess> {
                    ++calls;
                    if (use_htp) throw std::runtime_error("rpcmem unsupported");
                    return std::make_unique<DummySess>(DummySess{use_htp});
                },
                &append_htp,
                [&](const char*) { ++warns; });
            assert(s != nullptr && !s->htp_shared && !append_htp && primary_htp_untouched && calls == 2 && warns == 1);
        }
        // 10c. Both attempts failing MUST propagate exception (never swallow mandatory append failure).
        {
            bool append_htp = true; int warns = 0; int calls = 0; bool threw = false;
            try {
                auto s = voice_qnn::open_standalone_session(
                    [&](bool) -> std::unique_ptr<DummySess> {
                        ++calls;
                        throw std::runtime_error("context open failed");
                    },
                    &append_htp,
                    [&](const char*) { ++warns; });
                (void)s;
            } catch (const std::runtime_error&) {
                threw = true;
            }
            assert(threw && !append_htp && calls == 2 && warns == 1);
        }
        // 10d. allow_htp_shared=false skips the shared attempt and opens straight with CPU I/O.
        {
            bool append_htp = true; int warns = 0; int calls = 0;
            bool seen_use_htp = true;
            auto s = voice_qnn::open_standalone_session(
                [&](bool use_htp) -> std::unique_ptr<DummySess> {
                    ++calls;
                    seen_use_htp = use_htp;
                    return std::make_unique<DummySess>(DummySess{use_htp});
                },
                &append_htp,
                [&](const char*) { ++warns; },
                /*allow_htp_shared=*/false);
            assert(s != nullptr && !s->htp_shared && !seen_use_htp && !append_htp && calls == 1 && warns == 0);
        }
        // 10e. allow_htp_shared=false propagates open failure after a single CPU-only attempt.
        {
            bool append_htp = true; int warns = 0; int calls = 0; bool threw = false;
            bool seen_use_htp = true;
            try {
                auto s = voice_qnn::open_standalone_session(
                    [&](bool use_htp) -> std::unique_ptr<DummySess> {
                        ++calls;
                        seen_use_htp = use_htp;
                        throw std::runtime_error("cpu context open failed");
                    },
                    &append_htp,
                    [&](const char*) { ++warns; },
                    /*allow_htp_shared=*/false);
                (void)s;
            } catch (const std::runtime_error&) {
                threw = true;
            }
            assert(threw && !seen_use_htp && !append_htp && calls == 1 && warns == 1);
        }
    }

    // 11. Pure fail-closed shared EP context semantics (using the graph-map fake).
    {
        using Role = voice_qnn::SharedSessionRole;
        struct FakeSess { Role role; bool htp; };
        struct Faults {
            bool pf_pre_s = false, pf_pre_c = false, pf_post_s = false, pf_post_c = false;
            bool b4_pre_s = false, b4_pre_c = false, b4_post_s = false, b4_post_c = false;
        };
        auto make_open_fn = [](bool has_b4, Faults fl, std::vector<std::string>* gmap,
                               int* m1_opens, int* total_opens) {
            return [has_b4, fl, gmap, m1_opens, total_opens](
                       Role r, bool share, bool stop, bool htp) -> std::unique_ptr<FakeSess> {
                auto has_g = [&](const std::string& k) {
                    return std::find(gmap->begin(), gmap->end(), k) != gmap->end();
                };
                auto reg_g = [&](const std::string& k) {
                    if (has_g(k)) throw std::runtime_error("dup graph " + k);
                    gmap->push_back(k);
                };
                auto pop_g = [&](const std::string& k) {
                    auto it = std::find(gmap->begin(), gmap->end(), k);
                    if (it == gmap->end()) throw std::runtime_error("missing graph " + k);
                    gmap->erase(it);
                };
                ++(*total_opens);
                if (r == Role::Primary) {
                    ++(*m1_opens);
                    if (share) { reg_g("pf"); if (has_b4) reg_g("b4"); }
                } else if (r == Role::Prefill) {
                    if ((htp && fl.pf_pre_s) || (!htp && fl.pf_pre_c)) throw std::runtime_error("pf pre");
                    pop_g("pf");
                    if ((htp && fl.pf_post_s) || (!htp && fl.pf_post_c)) throw std::runtime_error("pf post");
                } else {
                    (void)stop;
                    if ((htp && fl.b4_pre_s) || (!htp && fl.b4_pre_c)) throw std::runtime_error("b4 pre");
                    pop_g("b4");
                    if ((htp && fl.b4_post_s) || (!htp && fl.b4_post_c)) throw std::runtime_error("b4 post");
                }
                return std::make_unique<FakeSess>(FakeSess{r, htp});
            };
        };

        // 11a. Trailing pf16 fails pre-consumption (both attempts):
        //   - Primary NEVER reopened (m1_opens == 1)
        //   - open fails closed (returns false, all sessions dropped)
        //   - dangling latches true
        //   - subsequent shared open fails closed immediately without touching graph map
        //   - intervening standalone non-shared open does NOT clear dangling
        {
            std::vector<std::string> gm;
            bool dangling = false;
            int m1_opens = 0, total_opens = 0, warns = 0;
            Faults fl; fl.pf_pre_s = true; fl.pf_pre_c = true;
            voice_qnn::SharedSessionGroup<std::unique_ptr<FakeSess>> g;
            const bool ok1 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/false, &dangling,
                make_open_fn(false, fl, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok1 && !g.m1 && !g.pf16 && !g.b4 && m1_opens == 1 && dangling && warns == 1);
            assert(gm.size() == 1 && gm[0] == "pf");

            // Subsequent shared-group open fails closed immediately without touching graph map.
            const std::vector<std::string> gm_snap = gm;
            const int opens_before = total_opens;
            const bool ok2 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/false, &dangling,
                make_open_fn(false, {}, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok2 && !g.m1 && !g.pf16 && total_opens == opens_before && gm == gm_snap && dangling);

            // Intervening standalone non-shared open (e.g., standalone .append) does NOT clear dangling.
            const bool ok_standalone = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/false, /*has_b4=*/false, &dangling,
                make_open_fn(false, {}, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(ok_standalone && g.m1 && g.share_group_closed && dangling && gm == gm_snap);
        }

        // 11b. Trailing pf16 fails post-consumption -> same pure fail-closed invariant.
        {
            std::vector<std::string> gm;
            bool dangling = false;
            int m1_opens = 0, total_opens = 0, warns = 0;
            Faults fl; fl.pf_post_s = true; fl.pf_post_c = true;
            voice_qnn::SharedSessionGroup<std::unique_ptr<FakeSess>> g;
            const bool ok1 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/false, &dangling,
                make_open_fn(false, fl, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok1 && !g.m1 && !g.pf16 && m1_opens == 1 && dangling && warns == 1);

            const int opens_before = total_opens;
            const bool ok2 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/true, &dangling,
                make_open_fn(true, {}, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok2 && total_opens == opens_before && dangling);
        }

        // 11c. Trailing b4 fails (pre-consumption and post-consumption) -> Primary never reopened,
        //      all opened sessions (m1 + pf16) dropped, dangling latched, next shared open blocked.
        for (bool post_fail : {false, true}) {
            std::vector<std::string> gm;
            bool dangling = false;
            int m1_opens = 0, total_opens = 0, warns = 0;
            Faults fl;
            if (post_fail) { fl.b4_post_s = true; fl.b4_post_c = true; }
            else { fl.b4_pre_s = true; fl.b4_pre_c = true; }
            voice_qnn::SharedSessionGroup<std::unique_ptr<FakeSess>> g;
            const bool ok1 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/true, &dangling,
                make_open_fn(true, fl, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok1 && !g.m1 && !g.pf16 && !g.b4 && m1_opens == 1 && dangling && warns == 1);

            const int opens_before = total_opens;
            const bool ok2 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/false, &dangling,
                make_open_fn(false, {}, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok2 && total_opens == opens_before && dangling);
        }

        // 11d. pf16 fails before consume while b4 later succeeds -> leftover "pf" MUST latch dangling.
        {
            std::vector<std::string> gm;
            bool dangling = false;
            int m1_opens = 0, total_opens = 0, warns = 0;
            Faults fl; fl.pf_pre_s = true; fl.pf_pre_c = true;
            voice_qnn::SharedSessionGroup<std::unique_ptr<FakeSess>> g;
            const bool ok1 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/true, &dangling,
                make_open_fn(true, fl, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok1 && !g.m1 && !g.pf16 && !g.b4 && m1_opens == 1 && dangling && warns == 1);
            assert(gm.size() == 1 && gm[0] == "pf");
            const int opens_before = total_opens;
            const bool ok2 = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/false, &dangling,
                make_open_fn(false, {}, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(!ok2 && total_opens == opens_before && dangling);
        }

        // 11e. Healthy trailing sibling delivers stop_share -> share_group_closed=true, dangling=false.
        {
            std::vector<std::string> gm;
            bool dangling = false;
            int m1_opens = 0, total_opens = 0, warns = 0;
            voice_qnn::SharedSessionGroup<std::unique_ptr<FakeSess>> g;
            const bool ok = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/true, /*has_b4=*/true, &dangling,
                make_open_fn(true, {}, &gm, &m1_opens, &total_opens),
                [&](const char*) { ++warns; }, &g);
            assert(ok && g.m1 && g.pf16 && g.b4 && g.share_group_closed && !dangling && gm.empty() && warns == 0);
        }
    }

    // 12. KvStateful output finiteness checks (`all_f32_finite`, `validate_kv_outputs_finite`,
    //     `validate_kv_chunk_outputs_finite`) reject non-finite k_out/v_out before KV scatter.
    {
        const float qnan = std::numeric_limits<float>::quiet_NaN();
        const float pinf = std::numeric_limits<float>::infinity();
        const float ninf = -std::numeric_limits<float>::infinity();

        std::vector<float> x_ok(20, 0.25f);
        assert(voice_qnn::all_f32_finite(x_ok.data(), x_ok.size()));
        assert(!voice_qnn::all_f32_finite(nullptr, 1u));
        x_ok[19] = qnan;
        assert(!voice_qnn::all_f32_finite(x_ok.data(), x_ok.size()));
        x_ok[19] = 0.25f;

        // Decode / B4 contiguous validation across 2 layers.
        std::vector<std::vector<float>> k_outs(2, std::vector<float>(8, 1.0f));
        std::vector<std::vector<float>> v_outs(2, std::vector<float>(8, -1.0f));
        assert(voice_qnn::validate_kv_outputs_finite(x_ok.data(), x_ok.size(), k_outs, v_outs, 8u));

        // Poison x_out
        x_ok[0] = pinf;
        assert(!voice_qnn::validate_kv_outputs_finite(x_ok.data(), x_ok.size(), k_outs, v_outs, 8u));
        x_ok[0] = 0.25f;

        // Poison layer-1 k_out with NaN
        k_outs[1][7] = qnan;
        assert(!voice_qnn::validate_kv_outputs_finite(x_ok.data(), x_ok.size(), k_outs, v_outs, 8u));
        k_outs[1][7] = 1.0f;

        // Poison layer-1 v_out with -Inf
        v_outs[1][3] = ninf;
        assert(!voice_qnn::validate_kv_outputs_finite(x_ok.data(), x_ok.size(), k_outs, v_outs, 8u));
        v_outs[1][3] = -1.0f;

        // Mismatched layer count / undersized buffers fail closed.
        std::vector<std::vector<float>> v_short(1, std::vector<float>(8, 0.0f));
        assert(!voice_qnn::validate_kv_outputs_finite(x_ok.data(), x_ok.size(), k_outs, v_short, 8u));
        assert(!voice_qnn::validate_kv_outputs_finite(x_ok.data(), x_ok.size(), k_outs, v_outs, 9u));

        // Chunked prefill strided validation: kv_heads=2, chunk_seq=4, valid_seq=2, head_dim=2.
        // Per-head stride = 8 floats; valid slice per head = [0..4), padding = [4..8).
        std::vector<std::vector<float>> ck(2, std::vector<float>(16, 0.5f));
        std::vector<std::vector<float>> cv(2, std::vector<float>(16, -0.5f));
        assert(voice_qnn::validate_kv_chunk_outputs_finite(
            x_ok.data(), 8u, ck, cv, /*kv_heads=*/2u, /*chunk_seq=*/4u, /*valid_seq=*/2u, /*head_dim=*/2u));
        // Non-finite in unused padding tail MUST be ignored.
        ck[0][5] = qnan;
        cv[1][14] = pinf;
        assert(voice_qnn::validate_kv_chunk_outputs_finite(
            x_ok.data(), 8u, ck, cv, 2u, 4u, 2u, 2u));
        // Non-finite inside valid slice of head 1 MUST be rejected.
        ck[1][8 + 3] = qnan;
        assert(!voice_qnn::validate_kv_chunk_outputs_finite(
            x_ok.data(), 8u, ck, cv, 2u, 4u, 2u, 2u));
        ck[1][8 + 3] = 0.5f;
        cv[0][1] = ninf;
        assert(!voice_qnn::validate_kv_chunk_outputs_finite(
            x_ok.data(), 8u, ck, cv, 2u, 4u, 2u, 2u));
        // valid_seq > chunk_seq fails closed.
        assert(!voice_qnn::validate_kv_chunk_outputs_finite(
            x_ok.data(), 8u, ck, cv, 2u, 4u, 5u, 2u));
    }

    // 13. POSIX ::read EINTR retry (`read_retry_eintr`, `Sha256::update_fd`).
    {
        // Invalid fd returns -1 immediately without looping.
        uint8_t dummy = 0u;
        errno = 0;
        assert(voice_qnn::read_retry_eintr(-1, &dummy, 1u) == -1);
        assert(errno == EBADF);

        static std::atomic<int> s_sigusr1_hits{0};
        auto handler = [](int) { s_sigusr1_hits.fetch_add(1, std::memory_order_relaxed); };
        struct sigaction sa {};
        struct sigaction old_sa {};
        sa.sa_handler = handler;
        sigemptyset(&sa.sa_mask);
        sa.sa_flags = 0;  // Disable SA_RESTART so blocking ::read returns EINTR.
        assert(::sigaction(SIGUSR1, &sa, &old_sa) == 0);

        int pipefd[2]{-1, -1};
        assert(::pipe(pipefd) == 0);
        const std::string payload = "BELLBIRD_EINTR_RETRY_PAYLOAD_0123456789ABCDEF";
        voice_qnn::Sha256 exp_h;
        exp_h.update(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
        const std::string exp_sha = exp_h.final_hex(64);

        const pthread_t reader_tid = ::pthread_self();
        std::thread writer([&]() {
            for (int i = 0; i < 5; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                ::pthread_kill(reader_tid, SIGUSR1);
            }
            const size_t half = payload.size() / 2u;
            assert(::write(pipefd[1], payload.data(), half) == static_cast<ssize_t>(half));
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            ::pthread_kill(reader_tid, SIGUSR1);
            assert(::write(pipefd[1], payload.data() + half, payload.size() - half) ==
                   static_cast<ssize_t>(payload.size() - half));
            ::close(pipefd[1]);
        });

        voice_qnn::Sha256 got_h;
        const bool ok = got_h.update_fd(pipefd[0]);
        ::close(pipefd[0]);
        writer.join();
        assert(::sigaction(SIGUSR1, &old_sa, nullptr) == 0);
        assert(ok);
        assert(s_sigusr1_hits.load() > 0);
        assert(got_h.final_hex(64) == exp_sha);
    }

    // 14. `FloatBuf` shared-memory RAII, move semantics, overflow guard, and atomic CPU fallback.
    {
        struct MockAllocState {
            size_t alloc_calls = 0u;
            size_t free_calls = 0u;
            size_t live_blocks = 0u;
            size_t fail_on_call = 0u;  // 1-indexed failure trigger (0 = never fail)
        };
        auto mock_alloc = [](void* ctx, size_t bytes) noexcept -> void* {
            auto* s = static_cast<MockAllocState*>(ctx);
            ++s->alloc_calls;
            if (s->fail_on_call != 0u && s->alloc_calls >= s->fail_on_call) {
                return nullptr;
            }
            void* p = std::malloc(bytes);
            if (p != nullptr) ++s->live_blocks;
            return p;
        };
        auto mock_free = [](void* ctx, void* ptr) noexcept {
            auto* s = static_cast<MockAllocState*>(ctx);
            if (ptr == nullptr) return;
            ++s->free_calls;
            assert(s->live_blocks > 0u);
            --s->live_blocks;
            std::free(ptr);
        };

        MockAllocState st{};
        const voice_qnn::FloatAllocOps ops{&st, mock_alloc, mock_free};

        // 14a. Basic shared alloc, fill values, move ctor/assign, zero-leak teardown.
        {
            voice_qnn::FloatBuf a;
            assert(a.try_assign_shared(ops, 8u, -100.0f));
            assert(a.is_shared() && a.size() == 8u && st.live_blocks == 1u);
            for (size_t i = 0; i < 8u; ++i) assert(a[i] == -100.0f);

            voice_qnn::FloatBuf b(std::move(a));
            assert(!a.is_shared() && a.empty());
            assert(b.is_shared() && b.size() == 8u && b[7] == -100.0f && st.live_blocks == 1u);

            voice_qnn::FloatBuf c;
            assert(c.try_assign_shared(ops, 4u, 0.0f));
            assert(st.live_blocks == 2u && c[0] == 0.0f && c[3] == 0.0f);
            c = std::move(b);
            assert(st.live_blocks == 1u && c.is_shared() && c.size() == 8u);
            assert(!b.is_shared() && b.empty());
        }
        assert(st.live_blocks == 0u && st.alloc_calls == st.free_calls);

        // 14b. Overflow & invalid-ops & count==0 edge cases.
        {
            voice_qnn::FloatBuf buf;
            assert(!buf.try_assign_shared(voice_qnn::FloatAllocOps{}, 4u, 0.0f));
            const size_t before_calls = st.alloc_calls;
            assert(!buf.try_assign_shared(ops, std::numeric_limits<size_t>::max(), 0.0f));
            assert(st.alloc_calls == before_calls);
            assert(buf.try_assign_shared(ops, 0u, 1.0f));
            assert(buf.empty() && !buf.is_shared());
            assert(st.alloc_calls == before_calls);
        }

        // 14c. Mid-group allocation failure rolls back all prior shared buffers and falls back uniformly to CPU.
        {
            MockAllocState fail_st{};
            fail_st.fail_on_call = 3u;
            const voice_qnn::FloatAllocOps fail_ops{&fail_st, mock_alloc, mock_free};

            std::vector<voice_qnn::FloatBuf> group(4u);
            bool all_ok = true;
            for (auto& b : group) {
                if (!b.try_assign_shared(fail_ops, 16u, 0.5f)) {
                    all_ok = false;
                    break;
                }
            }
            assert(!all_ok);
            assert(fail_st.live_blocks == 2u);
            // Rollback + uniform CPU fallback frees every prior shared allocation.
            group.clear();
            assert(fail_st.live_blocks == 0u && fail_st.free_calls == 2u);
            group.resize(4u);
            for (auto& b : group) {
                b.assign_cpu(16u, 0.5f);
                assert(!b.is_shared() && b.size() == 16u && b[0] == 0.5f);
            }

            // `validate_kv_outputs_finite` & `validate_kv_chunk_outputs_finite` work directly on `FloatBuf`.
            std::vector<float> x_ok(8u, 0.25f);
            std::vector<voice_qnn::FloatBuf> fk(2u), fv(2u);
            for (size_t l = 0; l < 2u; ++l) {
                assert(fk[l].try_assign_shared(ops, 16u, 0.5f));
                assert(fv[l].try_assign_shared(ops, 16u, -0.5f));
            }
            assert(voice_qnn::validate_kv_outputs_finite(x_ok.data(), 8u, fk, fv, 16u));
            assert(voice_qnn::validate_kv_chunk_outputs_finite(x_ok.data(), 8u, fk, fv, 2u, 4u, 2u, 2u));
            fk[1][9] = std::numeric_limits<float>::quiet_NaN();
            assert(!voice_qnn::validate_kv_chunk_outputs_finite(x_ok.data(), 8u, fk, fv, 2u, 4u, 2u, 2u));
        }
        assert(st.live_blocks == 0u && st.alloc_calls == st.free_calls);

        // 14d. `resolve_htp_shared_allocator` scopes input-descriptor probing to opted-in executors.
        {
            int direct_calls = 0;
            int probe_calls = 0;
            // Disabled skips both direct and probe.
            assert(!voice_qnn::resolve_htp_shared_allocator(
                /*enabled=*/false, /*allow_input_probe=*/true,
                [&]() { ++direct_calls; return true; },
                [&]() { ++probe_calls; return true; }));
            assert(direct_calls == 0 && probe_calls == 0);

            // Direct success short-circuits before probe.
            assert(voice_qnn::resolve_htp_shared_allocator(
                /*enabled=*/true, /*allow_input_probe=*/true,
                [&]() { ++direct_calls; return true; },
                [&]() { ++probe_calls; return true; }));
            assert(direct_calls == 1 && probe_calls == 0);

            // Direct failure with allow_input_probe=false MUST NOT call probe (preserves existing executors).
            direct_calls = 0;
            probe_calls = 0;
            assert(!voice_qnn::resolve_htp_shared_allocator(
                /*enabled=*/true, /*allow_input_probe=*/false,
                [&]() { ++direct_calls; return false; },
                [&]() { ++probe_calls; return true; }));
            assert(direct_calls == 1 && probe_calls == 0);

            // Direct failure with allow_input_probe=true falls back to descriptor probe and succeeds.
            direct_calls = 0;
            probe_calls = 0;
            assert(voice_qnn::resolve_htp_shared_allocator(
                /*enabled=*/true, /*allow_input_probe=*/true,
                [&]() { ++direct_calls; return false; },
                [&]() { ++probe_calls; return true; }));
            assert(direct_calls == 1 && probe_calls == 1);
        }
        // 14e. Per-subgraph `QnnHtpShared` policy + `allow_htp_shared=false` fail-closed group open.
        {
            bool parsed = false;
            assert(!voice_qnn::parse_env_bool_flag(nullptr, &parsed));
            assert(!voice_qnn::parse_env_bool_flag("", &parsed));
            assert(!voice_qnn::parse_env_bool_flag("maybe", &parsed));
            assert(!voice_qnn::parse_env_bool_flag("1", nullptr));
            for (const char* t : {"1", "true", "TRUE", "on", "Yes"}) {
                parsed = false;
                assert(voice_qnn::parse_env_bool_flag(t, &parsed) && parsed);
            }
            for (const char* f : {"0", "false", "FALSE", "off", "No"}) {
                parsed = true;
                assert(voice_qnn::parse_env_bool_flag(f, &parsed) && !parsed);
            }

            // Default: Ming stateless subgraphs, NPU vocoder (`dec_*`), and tiny ACE DiT glue disabled;
            // ACE main compute and VoxCPM2 enabled.
            assert(!voice_qnn::subgraph_uses_htp_shared("ming.dit", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("ming.dec0", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("ming.prefill0", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("ming.wave0", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("dec_pre", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("dec_front", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("dec_tail", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("front_cond", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("front_step", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("tail", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("tail_s256", nullptr, nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("tail_s128", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("music0", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("music5", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("write", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("dspark_draft", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("head_raw", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("dit0_s256", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("dit2", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("voxcpm2.base_lm.p0", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("voxcpm2.locdit.b1", nullptr, nullptr));
            assert(voice_qnn::subgraph_uses_htp_shared("voxcpm2.locenc.b1", nullptr, nullptr));

            // Global kill-switch disables everything and overrides stateless override.
            assert(!voice_qnn::subgraph_uses_htp_shared("voxcpm2.base_lm.p0", "1", nullptr));
            assert(!voice_qnn::subgraph_uses_htp_shared("music0", "1", "1"));
            assert(!voice_qnn::subgraph_uses_htp_shared("ming.dit", "1", "1"));
            assert(!voice_qnn::subgraph_uses_htp_shared("dec_pre", "1", "1"));
            assert(!voice_qnn::subgraph_uses_htp_shared("tail_s256", "1", "1"));

            // Explicit stateless override applies to ming.*, dec_*, and tiny ACE glue when global kill-switch is off.
            assert(voice_qnn::subgraph_uses_htp_shared("ming.dit", nullptr, "1"));
            assert(voice_qnn::subgraph_uses_htp_shared("ming.dec3", "0", "true"));
            assert(!voice_qnn::subgraph_uses_htp_shared("ming.wave5", "0", "0"));
            assert(voice_qnn::subgraph_uses_htp_shared("dec_pre", nullptr, "1"));
            assert(voice_qnn::subgraph_uses_htp_shared("dec_front", "0", "true"));
            assert(voice_qnn::subgraph_uses_htp_shared("dec_tail", "0", "1"));
            assert(voice_qnn::subgraph_uses_htp_shared("front_cond", nullptr, "1"));
            assert(voice_qnn::subgraph_uses_htp_shared("front_step", "0", "yes"));
            assert(voice_qnn::subgraph_uses_htp_shared("tail", nullptr, "on"));
            assert(voice_qnn::subgraph_uses_htp_shared("tail_s256", "0", "1"));
            assert(!voice_qnn::subgraph_uses_htp_shared("tail_s256", "0", "0"));

            // `is_qnn_mem_register_error` detects QNN HTP FastRPC mapping failures safely.
            assert(!voice_qnn::is_qnn_mem_register_error(nullptr));
            assert(!voice_qnn::is_qnn_mem_register_error(""));
            assert(!voice_qnn::is_qnn_mem_register_error("generic runtime failure"));
            assert(!voice_qnn::is_qnn_mem_register_error("QNN error handle: 8002"));
            assert(!voice_qnn::is_qnn_mem_register_error("MEMREGISTER lowercase mismatch"));
            assert(voice_qnn::is_qnn_mem_register_error("Failed to call memRegister for tensor"));
            assert(voice_qnn::is_qnn_mem_register_error("QNN execution failed: QNN error handle: 8003"));
            assert(voice_qnn::is_qnn_mem_register_error("memRegister failed with QNN error handle: 8003"));
            assert(voice_qnn::is_qnn_mem_register_error("QNN error handle: 8003: mapping exhausted"));
            assert(voice_qnn::is_qnn_mem_register_error("QNN error handle: 8003)"));
            assert(!voice_qnn::is_qnn_mem_register_error("QNN error handle: 80030"));
            assert(!voice_qnn::is_qnn_mem_register_error("QNN error handle: 8003X"));
            assert(!voice_qnn::is_qnn_mem_register_error("aQNN error handle: 8003"));
            assert(voice_qnn::is_qnn_mem_register_error("QNN error handle: 80030; QNN error handle: 8003"));

            // `try_open_shared_session_group_fail_closed(..., allow_htp_shared=false)` never tries shared=true.
            struct FakeSess { int id = 0; };
            bool dangling = false;
            std::vector<bool> seen_shared;
            voice_qnn::SharedSessionGroup<std::unique_ptr<FakeSess>> grp;
            const bool ok = voice_qnn::try_open_shared_session_group_fail_closed(
                /*has_pf16=*/false, /*has_b4=*/false, &dangling,
                [&](voice_qnn::SharedSessionRole, bool, bool, bool use_htp_shared) {
                    seen_shared.push_back(use_htp_shared);
                    return std::make_unique<FakeSess>();
                },
                [](const char*) {},
                &grp,
                /*allow_htp_shared=*/false);
            assert(ok && !dangling && !grp.htp_shared_enabled && grp.m1 != nullptr);
            assert(seen_shared.size() == 1u && !seen_shared[0]);

            // `parse_rpc_control_latency_us` parsing, whitespace trimming & fail-safe bounds.
            assert(voice_qnn::parse_env_bool_flag("  yes \t", &parsed) && parsed);
            assert(voice_qnn::parse_env_bool_flag(" off\n", &parsed) && !parsed);
            assert(voice_qnn::parse_rpc_control_latency_us(nullptr) == 100u);
            assert(voice_qnn::parse_rpc_control_latency_us("") == 100u);
            assert(voice_qnn::parse_rpc_control_latency_us("   ") == 100u);
            assert(voice_qnn::parse_rpc_control_latency_us("0") == 0u);
            assert(voice_qnn::parse_rpc_control_latency_us("off") == 0u);
            assert(voice_qnn::parse_rpc_control_latency_us(" FALSE ") == 0u);
            assert(voice_qnn::parse_rpc_control_latency_us(" 50 ") == 50u);
            assert(voice_qnn::parse_rpc_control_latency_us("10000") == 10000u);
            assert(voice_qnn::parse_rpc_control_latency_us("10001") == 100u);
            assert(voice_qnn::parse_rpc_control_latency_us("-1") == 100u);
            assert(voice_qnn::parse_rpc_control_latency_us("abc") == 100u);

            // 14f. `open_session_with_rpc_latency_fallback`:
            // - Shared EP context (`share_ctx=true`) NEVER retries `Ort::Session` on failure (fail-closed).
            // - `use_htp_shared=true` NEVER misattributes `QnnHtpShared` failure to `rpc_control_latency`.
            // - `AppendExecutionProvider` rejection falls back cleanly and latches `rpc_lat_unsupported`.
            // - Standalone CPU-IO (`!share_ctx && !use_htp_shared`) retries once and latches globally.
            {
                bool rpc_unsup = false;
                uint32_t active_lat = 100u;
                int sess_calls = 0;
                bool threw = false;
                try {
                    (void)voice_qnn::open_session_with_rpc_latency_fallback(
                        100u, /*share_ctx=*/true, /*use_htp_shared=*/false,
                        &rpc_unsup, &active_lat,
                        [](uint32_t lat) { return lat; },
                        [&](uint32_t) -> std::unique_ptr<FakeSess> {
                            ++sess_calls;
                            throw std::runtime_error("shared session failure");
                        },
                        [](const char*) {});
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                assert(threw && sess_calls == 1 && !rpc_unsup && active_lat == 100u);

                // `use_htp_shared=true` propagates straight to `QnnHtpShared` fallback without retrying rpc_lat.
                sess_calls = 0;
                threw = false;
                try {
                    (void)voice_qnn::open_session_with_rpc_latency_fallback(
                        100u, /*share_ctx=*/false, /*use_htp_shared=*/true,
                        &rpc_unsup, &active_lat,
                        [](uint32_t lat) { return lat; },
                        [&](uint32_t) -> std::unique_ptr<FakeSess> {
                            ++sess_calls;
                            throw std::runtime_error("htp_shared unsupported");
                        },
                        [](const char*) {});
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                assert(threw && sess_calls == 1 && !rpc_unsup);

                // Standalone CPU-IO retries with rpc_lat=0 and latches `rpc_unsup=true` for subsequent opens.
                std::vector<uint32_t> seen_lats;
                auto s1 = voice_qnn::open_session_with_rpc_latency_fallback(
                    100u, /*share_ctx=*/false, /*use_htp_shared=*/false,
                    &rpc_unsup, &active_lat,
                    [](uint32_t lat) { return lat; },
                    [&](uint32_t lat) -> std::unique_ptr<FakeSess> {
                        seen_lats.push_back(lat);
                        if (lat > 0u) throw std::runtime_error("rpc_control_latency rejected");
                        return std::make_unique<FakeSess>();
                    },
                    [](const char*) {});
                assert(s1 != nullptr && rpc_unsup && active_lat == 0u);
                assert(seen_lats.size() == 2u && seen_lats[0] == 100u && seen_lats[1] == 0u);

                // Next subgraph skips 100us immediately due to latched `rpc_unsup`.
                auto s2 = voice_qnn::open_session_with_rpc_latency_fallback(
                    100u, /*share_ctx=*/false, /*use_htp_shared=*/false,
                    &rpc_unsup, &active_lat,
                    [](uint32_t lat) { return lat; },
                    [&](uint32_t lat) -> std::unique_ptr<FakeSess> {
                        seen_lats.push_back(lat);
                        return std::make_unique<FakeSess>();
                    },
                    [](const char*) {});
                assert(s2 != nullptr && active_lat == 0u && seen_lats.size() == 3u && seen_lats[2] == 0u);

                // Options-build rejection (`AppendExecutionProvider`) falls back even with `share_ctx=true`,
                // verified with a move-only options type matching `Ort::SessionOptions`.
                struct MoveOnlyOpts {
                    uint32_t lat = 0u;
                    explicit MoveOnlyOpts(uint32_t l) : lat(l) {}
                    MoveOnlyOpts(const MoveOnlyOpts&) = delete;
                    MoveOnlyOpts& operator=(const MoveOnlyOpts&) = delete;
                    MoveOnlyOpts(MoveOnlyOpts&&) noexcept = default;
                    MoveOnlyOpts& operator=(MoveOnlyOpts&&) noexcept = default;
                };
                bool opts_unsup = false;
                uint32_t opts_active = 100u;
                std::vector<uint32_t> opts_lats;
                auto s3 = voice_qnn::open_session_with_rpc_latency_fallback(
                    100u, /*share_ctx=*/true, /*use_htp_shared=*/true,
                    &opts_unsup, &opts_active,
                    [&](uint32_t lat) -> MoveOnlyOpts {
                        opts_lats.push_back(lat);
                        if (lat > 0u) throw std::runtime_error("rpc_control_latency unsupported");
                        return MoveOnlyOpts(lat);
                    },
                    [&](const MoveOnlyOpts& opts) -> std::unique_ptr<FakeSess> {
                        assert(opts.lat == 0u);
                        return std::make_unique<FakeSess>();
                    },
                    [](const char*) {});
                assert(s3 != nullptr && opts_unsup && opts_active == 0u);
                assert(opts_lats.size() == 2u && opts_lats[0] == 100u && opts_lats[1] == 0u);

                // Unclassified/OOM/Model errors in options or standalone open MUST NOT retry.
                for (const char* msg : {"unknown provider option", "Cannot allocate memory", "INVALID_GRAPH"}) {
                    bool unsup = false;
                    uint32_t active = 100u;
                    int calls = 0;
                    bool caught = false;
                    try {
                        (void)voice_qnn::open_session_with_rpc_latency_fallback(
                            100u, /*share_ctx=*/false, /*use_htp_shared=*/false,
                            &unsup, &active,
                            [&](uint32_t lat) { ++calls; if (calls == 1) throw std::runtime_error(msg); return lat; },
                            [](uint32_t) -> std::unique_ptr<FakeSess> { return std::make_unique<FakeSess>(); },
                            [](const char*) {});
                    } catch (const std::runtime_error&) { caught = true; }
                    assert(caught && calls == 1 && !unsup && active == 100u);
                }
            }

            // 14h. OpenFailure classification, stateless retry guard & shared-group registration boundary.
            {
                using OF = voice_qnn::OpenFailure;
                assert(voice_qnn::classify_open_failure(std::bad_alloc{}) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("memRegister: std::bad_alloc")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("QnnHtpShared: OOM")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("QnnHtpShared: OUT OF MEMORY")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("memRegister: OUT_OF_MEMORY")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("memRegister: ENOMEM")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("not enough memory")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("insufficient memory")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("failed to allocate memory")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("memRegister: cannot allocate memory")) == OF::Resource);
                assert(voice_qnn::classify_open_failure(std::runtime_error("QnnHtpShared INVALID_GRAPH")) == OF::Model);
                assert(voice_qnn::classify_open_failure(std::runtime_error("QNN error handle: 8003")) == OF::SharedIo);
                assert(voice_qnn::classify_open_failure(std::runtime_error("QNN error handle: 8003X")) == OF::Other);
                assert(voice_qnn::classify_open_failure(std::runtime_error("rpc_control_latency")) == OF::Rpc);
                assert(voice_qnn::classify_open_failure(std::runtime_error("mystery error")) == OF::Other);
                // Word-boundary check: "oom" inside normal words must not misclassify as Resource.
                assert(voice_qnn::classify_open_failure(std::runtime_error("headroom exhausted")) == OF::Other);

                int runs = 0, downs = 0;
                const int32_t rc = voice_qnn::run_stateless_with_io_fallback(
                    true,
                    [&]() -> int32_t {
                        if (++runs == 1) throw std::runtime_error("QNN error handle: 8003");
                        return 0;
                    },
                    [&]() { ++downs; });
                assert(rc == 0 && runs == 2 && downs == 1);

                for (const char* no_retry : {
                         "failed to allocate memory",
                         "memRegister: std::bad_alloc",
                         "memRegister: OUT_OF_MEMORY",
                         "memRegister: ENOMEM",
                         "QnnHtpShared: OOM",
                         "INVALID_GRAPH",
                         "memRegister: allocate memory",
                         "QNN error handle: 8003X",
                         "mystery"}) {
                    runs = 0; downs = 0;
                    bool caught = false;
                    try {
                        (void)voice_qnn::run_stateless_with_io_fallback(
                            true,
                            [&]() -> int32_t { ++runs; throw std::runtime_error(no_retry); },
                            [&]() { ++downs; });
                    } catch (const std::runtime_error&) { caught = true; }
                    assert(caught && runs == 1 && downs == 0);
                }

                // Independent (non-shared) open MUST NOT retry on memRegister: OUT_OF_MEMORY.
                {
                    int open_calls = 0;
                    bool caught_oom = false;
                    try {
                        (void)voice_qnn::open_shared_session_group(
                            false, false,
                            [&](voice_qnn::SharedSessionRole, bool, bool, bool) -> std::unique_ptr<FakeSess> {
                                ++open_calls;
                                throw std::runtime_error("memRegister: OUT_OF_MEMORY");
                            },
                            [](const char*) {}, true);
                    } catch (const std::runtime_error&) { caught_oom = true; }
                    assert(caught_oom && open_calls == 1);
                }

                float buf[3] = {1.0f, 2.0f, 3.0f};
                voice_qnn::invalidate_stateless_output(buf, 3u);
                assert(!voice_qnn::all_f32_finite(buf, 3u));

                // Pre-registration failure (bad_alloc building options) MUST NOT latch dangling.
                bool dangling = false;
                bool primary_entered = false;
                bool threw = false;
                voice_qnn::SharedSessionGroup<std::unique_ptr<FakeSess>> grp;
                try {
                    (void)voice_qnn::try_open_shared_session_group_fail_closed(
                        true, false, &dangling,
                        [&](voice_qnn::SharedSessionRole, bool, bool, bool) -> std::unique_ptr<FakeSess> {
                            throw std::bad_alloc{};
                        },
                        [](const char*) {}, &grp, true, &primary_entered);
                } catch (const std::bad_alloc&) { threw = true; }
                assert(threw && !primary_entered && !dangling);

                // Post-registration Primary failure MUST latch dangling and MUST NOT retry Primary.
                int p_calls = 0;
                const bool ok_post = voice_qnn::try_open_shared_session_group_fail_closed(
                    true, false, &dangling,
                    [&](voice_qnn::SharedSessionRole, bool, bool, bool) -> std::unique_ptr<FakeSess> {
                        ++p_calls;
                        primary_entered = true;
                        throw std::runtime_error("QnnHtpShared post-enter failure");
                    },
                    [](const char*) {}, &grp, true, &primary_entered);
                assert(!ok_post && p_calls == 1 && dangling);
            }

            // 14g. `stateless_plan_uses_htp_shared` caps oversized stateless I/O to 16 MiB
            // (preserving QnnHtpShared on DiT / small subgraphs and freeing domain mappings on dec_front/dec_tail).
            {
                auto make_slot = [](const char* name, size_t numel) {
                    voice_qnn::StatelessSlot s;
                    s.name = name;
                    s.numel = numel;
                    return s;
                };
                // Empty plan <= 16 MiB.
                voice_qnn::StatelessPlan empty_plan;
                assert(voice_qnn::stateless_plan_uses_htp_shared(empty_plan));

                // Exact 16 MiB (4M floats) returns true; 16 MiB + 4 bytes returns false.
                const size_t exact_16m_floats = voice_qnn::kMaxStatelessHtpSharedBytes / sizeof(float);
                voice_qnn::StatelessPlan exact_plan;
                exact_plan.inputs.push_back(make_slot("in", exact_16m_floats));
                assert(voice_qnn::stateless_plan_uses_htp_shared(exact_plan));

                voice_qnn::StatelessPlan over_by_one;
                over_by_one.inputs.push_back(make_slot("in", exact_16m_floats));
                over_by_one.outputs.push_back(make_slot("out", 1u));
                assert(!voice_qnn::stateless_plan_uses_htp_shared(over_by_one));

                // Real ACE shapes: dit0_s256 (~6.2 MiB) & dit0_long (~12.4 MiB) keep QnnHtpShared.
                voice_qnn::StatelessPlan dit0_s256;
                dit0_s256.inputs.push_back(make_slot("x", 384u * 2048u));
                dit0_s256.inputs.push_back(make_slot("mask", 384u * 384u));
                dit0_s256.outputs.push_back(make_slot("y", 384u * 2048u));
                assert(voice_qnn::stateless_plan_uses_htp_shared(dit0_s256));

                voice_qnn::StatelessPlan dit0_long;
                dit0_long.inputs.push_back(make_slot("x", 768u * 2048u));
                dit0_long.inputs.push_back(make_slot("mask", 768u));
                dit0_long.outputs.push_back(make_slot("y", 768u * 2048u));
                assert(voice_qnn::stateless_plan_uses_htp_shared(dit0_long));

                // dec_front (~69.2 MiB) exceeds 16 MiB -> CPU zero-copy.
                voice_qnn::StatelessPlan dec_front;
                dec_front.inputs.push_back(make_slot("side_in", 1024u * 64u * 8u));
                dec_front.outputs.push_back(make_slot("b4_out", 512u * 256u * 128u));
                assert(!voice_qnn::stateless_plan_uses_htp_shared(dec_front));

                // dec_tail (16 strip inputs + spectrum output ~= 31.4 MiB) exceeds 16 MiB -> CPU zero-copy.
                voice_qnn::StatelessPlan dec_tail;
                for (int i = 0; i < 16; ++i) {
                    const size_t strip_w = (i == 0 || i == 15) ? 11u : 14u;
                    dec_tail.inputs.push_back(make_slot("strip", 512u * 64u * strip_w));
                }
                dec_tail.outputs.push_back(make_slot("spectrum", 2u * 64u * 2048u));
                assert(!voice_qnn::stateless_plan_uses_htp_shared(dec_tail));

                // Overflow checks: single-slot multiplication overflow & cross-slot addition overflow.
                voice_qnn::StatelessPlan mul_overflow;
                mul_overflow.inputs.push_back(make_slot("huge", std::numeric_limits<size_t>::max() / sizeof(float) + 1u));
                assert(!voice_qnn::stateless_plan_uses_htp_shared(mul_overflow));

                voice_qnn::StatelessPlan add_overflow;
                add_overflow.inputs.push_back(make_slot("a", std::numeric_limits<size_t>::max() / sizeof(float)));
                add_overflow.outputs.push_back(make_slot("b", 1u));
                assert(!voice_qnn::stateless_plan_uses_htp_shared(add_overflow, std::numeric_limits<size_t>::max()));
            }
        }
    }

    // RolePerfStat accumulation, immediate first emit, perf-transition flush, 250ms interval flush,
    // reset on disabled, and subgraph ID sanitization.
    {
        assert(voice_qnn::sanitize_subgraph_id("GraphA") == "grapha");
        assert(voice_qnn::sanitize_subgraph_id("voxcpm2.locdit.b1") == "voxcpm2.locdit.b1");
        assert(voice_qnn::sanitize_subgraph_id("bad sg=1") == "custom");
        assert(voice_qnn::sanitize_subgraph_id(std::string(33, 'a')) == "custom");
        assert(voice_qnn::sanitize_subgraph_id("../escape") == "custom");
        assert(voice_qnn::sanitize_subgraph_id(".hidden") == "custom");
        assert(voice_qnn::sanitize_subgraph_id("trail.") == "custom");
        assert(voice_qnn::sanitize_subgraph_id("a..b") == "custom");
        assert(voice_qnn::sanitize_subgraph_id("song.mp3") == "custom");
        assert(voice_qnn::sanitize_subgraph_id("00-11-22-33-44-55") == "custom");

        assert(std::string(voice_qnn::role_stat_name(0u)) == "pri");
        assert(std::string(voice_qnn::role_stat_name(1u)) == "pf16");
        assert(std::string(voice_qnn::role_stat_name(2u)) == "aux");
        assert(std::string(voice_qnn::normalize_htp_shared_perf_tag("ok")) == "ok");
        assert(std::string(voice_qnn::normalize_htp_shared_perf_tag("off")) == "off");
        assert(std::string(voice_qnn::normalize_htp_shared_perf_tag("fallback")) == "fallback");
        assert(std::string(voice_qnn::normalize_htp_shared_perf_tag("ok/fallback")) == "fallback");
        assert(std::string(voice_qnn::normalize_htp_shared_perf_tag("ok/off")) == "ok");
        assert(std::string(voice_qnn::normalize_htp_shared_perf_tag("off/off")) == "off");

        char open_buf[512];
        const int open_n = voice_qnn::format_qnn_open_line(
            open_buf, sizeof(open_buf), 123456, "voxcpm2.locdit.b1", "qnn:v79",
            1u, "ok", 1u, 1u, 0u, 42.5);
        assert(open_n > 0);
        assert(std::string(open_buf) ==
               "ev=qnn_open t_ms=123456 sg=voxcpm2.locdit.b1 target=qnn:v79 init_perf=1 htp_shared=ok rpc_lat_ok=1 share_ctx=1 vtcm_mb=0 open_ms=42.50");
        assert(voice_qnn::format_qnn_open_line(
                   open_buf, sizeof(open_buf), 123456, "bad sg=1", "qnn:v79",
                   1u, "ok", 1u, 1u, 0u, 1.0) > 0);
        assert(std::string(open_buf).find(" sg=custom ") != std::string::npos);

        std::vector<std::string> emitted;
        auto sink = [&](const char* line) { emitted.emplace_back(line); };
        voice_qnn::RolePerfStat rs{};
        // First call in an active profiling window MUST emit immediately (!emitted_once).
        voice_qnn::record_role_stat_step(rs, "GraphA", 0u, 1u, "ok", 1u, 1u, 0u, 1500u, 500u, 1000, sink);
        assert(emitted.size() == 1u);
        assert(emitted[0] ==
               "ev=qnn_stat t_ms=1000 sg=grapha role=pri init_perf=1 perf=1 calls=1 ovr=0 run_ms=1.50 bnd_ms=0.50 htp_shared=ok");
        // Subsequent calls within 250ms at same perf accumulate without emitting.
        voice_qnn::record_role_stat_step(rs, "ace_lm.p0", 0u, 1u, "ok", 1u, 1u, 0u, 2500u, 300u, 1100, sink);
        assert(emitted.size() == 1u);
        // Perf transition to perf=2 MUST flush the previous perf=1 bucket first.
        voice_qnn::record_role_stat_step(rs, "ace_lm.p0", 0u, 1u, "ok", 2u, 1u, 1u, 4000u, 1000u, 1200, sink);
        assert(emitted.size() == 2u);
        assert(emitted[1] ==
               "ev=qnn_stat t_ms=1200 sg=ace_lm.p0 role=pri init_perf=1 perf=1 calls=1 ovr=0 run_ms=2.50 bnd_ms=0.30 htp_shared=ok");
        // Elapsed >= 250ms flushes the perf=2 bucket.
        voice_qnn::record_role_stat_step(rs, "ace_lm.p0", 0u, 1u, "ok", 2u, 1u, 1u, 1000u, 200u, 1450, sink);
        assert(emitted.size() == 3u);
        assert(emitted[2] ==
               "ev=qnn_stat t_ms=1450 sg=ace_lm.p0 role=pri init_perf=1 perf=2 calls=2 ovr=2 run_ms=5.00 bnd_ms=1.20 htp_shared=ok");
        // Empty flush emits nothing; pending call flushes on close.
        voice_qnn::flush_role_stat(rs, "ace_lm.p0", 0u, 1u, "ok", 1500, sink);
        assert(emitted.size() == 3u);
        voice_qnn::record_role_stat_step(rs, "ace_lm.p0", 0u, 1u, "ok", 2u, 1u, 0u, 500u, 100u, 1550, sink);
        assert(emitted.size() == 3u);
        // Resetting clears stale deltas and restarts emitted_once for the next capture session.
        voice_qnn::reset_role_stat(rs);
        voice_qnn::flush_role_stat(rs, "ace_lm.p0", 0u, 1u, "ok", 1600, sink);
        assert(emitted.size() == 3u);
        voice_qnn::record_role_stat_step(rs, "ace_lm.p0", 0u, 1u, "ok", 2u, 1u, 0u, 750u, 250u, 1610, sink);
        assert(emitted.size() == 4u);
        assert(emitted[3] ==
               "ev=qnn_stat t_ms=1610 sg=ace_lm.p0 role=pri init_perf=1 perf=2 calls=1 ovr=0 run_ms=0.75 bnd_ms=0.25 htp_shared=ok");
    }

    // ace-v6 batch KV append selector and multi-seq spec inference (n = 1, 4, 16)
    {
        const std::vector<size_t> v6_seqs{1u, 4u, 16u};
        const size_t kNoMatch = static_cast<size_t>(-1);
        assert(voice_qnn::select_kv_pair_append_index({}, 1u) == kNoMatch);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 0u) == kNoMatch);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 1u) == 0u);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 2u) == 1u);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 3u) == 1u);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 4u) == 1u);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 5u) == 2u);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 15u) == 2u);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 16u) == 2u);
        assert(voice_qnn::select_kv_pair_append_index(v6_seqs, 17u) == kNoMatch);

        // Single-seq ace-v5 fallback only matches m == 1.
        const std::vector<size_t> v5_seqs{1u};
        assert(voice_qnn::select_kv_pair_append_index(v5_seqs, 1u) == 0u);
        assert(voice_qnn::select_kv_pair_append_index(v5_seqs, 2u) == kNoMatch);

        // infer_kv_pair_append_spec accepts seq_len = 1, 4, 16 matching primary dims.
        voice_qnn::KvPairSpec primary{};
        primary.seq_len = 8u;
        primary.hidden_dim = 2048u;
        primary.ctrl_dim = 1536u;
        primary.layers = 5u;
        primary.kv_heads = 2u;
        primary.max_seq = 1152u;
        primary.head_dim = 256u;

        auto make_td = [](const std::string& name, std::vector<int64_t> sh, bool f16) {
            voice_qnn::TensorDesc d;
            d.name = name;
            d.is_tensor = true;
            d.is_float16 = f16;
            d.is_float32 = !f16;
            d.shape = std::move(sh);
            return d;
        };
        for (int64_t seq : {1LL, 4LL, 16LL}) {
            std::vector<voice_qnn::TensorDesc> ins{
                make_td("taps_in", {seq, 10240}, true),
                make_td("rope_in", {seq, 256}, false),
            };
            std::vector<voice_qnn::TensorDesc> outs{
                make_td("k_new", {5, 2, seq, 256}, true),
                make_td("v_new", {5, 2, seq, 256}, true),
            };
            voice_qnn::KvPairAppendSpec spec{};
            std::string err;
            assert(voice_qnn::infer_kv_pair_append_spec(primary, ins, outs, &spec, &err));
            assert(spec.seq_len == static_cast<size_t>(seq));
            assert(spec.taps_dim == 10240u && spec.layers == 5u && spec.kv_heads == 2u && spec.head_dim == 256u);
        }

        // Error cases: rope seq mismatch, k_new seq mismatch, seq > max_seq, zero seq.
        std::string err;
        voice_qnn::KvPairAppendSpec bad_spec{};
        assert(!voice_qnn::infer_kv_pair_append_spec(
            primary,
            {make_td("taps_in", {4, 10240}, true), make_td("rope_in", {1, 256}, false)},
            {make_td("k_new", {5, 2, 4, 256}, true), make_td("v_new", {5, 2, 4, 256}, true)},
            &bad_spec, &err));
        assert(!voice_qnn::infer_kv_pair_append_spec(
            primary,
            {make_td("taps_in", {16, 10240}, true), make_td("rope_in", {16, 256}, false)},
            {make_td("k_new", {5, 2, 4, 256}, true), make_td("v_new", {5, 2, 4, 256}, true)},
            &bad_spec, &err));
        assert(!voice_qnn::infer_kv_pair_append_spec(
            primary,
            {make_td("taps_in", {1153, 10240}, true), make_td("rope_in", {1153, 256}, false)},
            {make_td("k_new", {5, 2, 1153, 256}, true), make_td("v_new", {5, 2, 1153, 256}, true)},
            &bad_spec, &err));
        assert(!voice_qnn::infer_kv_pair_append_spec(
            primary,
            {make_td("taps_in", {0, 10240}, true), make_td("rope_in", {0, 256}, false)},
            {make_td("k_new", {5, 2, 0, 256}, true), make_td("v_new", {5, 2, 0, 256}, true)},
            &bad_spec, &err));

        // Partial commit advances valid_len by m (not padded run_seq).
        uint32_t valid_len = 10u;
        const std::vector<uint16_t> finite_kv(5u * 2u * 4u * 256u, 0x3C00u);
        assert(voice_qnn::try_commit_kv_pair_append_step(
            &valid_len, 10u, 3u, finite_kv.data(), finite_kv.data(), finite_kv.size()));
        assert(valid_len == 13u);

        // kv_pair_valid_rows_f16_finite:
        // (a) NaN/Inf ONLY in unused padding row [m..run_seq) across all heads MUST PASS.
        const size_t heads_total = 5u * 2u;
        const size_t run_seq = 4u;
        const size_t valid_rows = 3u;
        const size_t head_dim = 256u;
        const size_t head_stride = run_seq * head_dim;
        std::vector<uint16_t> padded_kv(heads_total * head_stride, 0x3C00u);
        for (size_t lh = 0u; lh < heads_total; ++lh) {
            for (size_t d = 0u; d < head_dim; ++d) {
                const uint16_t bad = ((lh + d) & 1u) ? 0x7E00u : 0x7C00u; // NaN / +Inf
                padded_kv[lh * head_stride + valid_rows * head_dim + d] = bad;
            }
        }
        assert(voice_qnn::kv_pair_valid_rows_f16_finite(
            padded_kv.data(), heads_total, run_seq, valid_rows, head_dim));
        // Full-row validation (valid_rows == run_seq) MUST reject the non-finite row.
        assert(!voice_qnn::kv_pair_valid_rows_f16_finite(
            padded_kv.data(), heads_total, run_seq, run_seq, head_dim));

        // (b) NaN/Inf in a valid row [0..m) of a later head (lh > 0) MUST FAIL.
        std::vector<uint16_t> bad_later_head = padded_kv;
        bad_later_head[7u * head_stride + 2u * head_dim + 19u] = 0xFC00u; // -Inf in lh=7, row=2
        assert(!voice_qnn::kv_pair_valid_rows_f16_finite(
            bad_later_head.data(), heads_total, run_seq, valid_rows, head_dim));
        std::vector<uint16_t> bad_nan_later_head = padded_kv;
        bad_nan_later_head[1u * head_stride + 0u * head_dim + 0u] = 0x7E01u; // NaN in lh=1, row=0
        assert(!voice_qnn::kv_pair_valid_rows_f16_finite(
            bad_nan_later_head.data(), heads_total, run_seq, valid_rows, head_dim));

        // Fail-closed on valid_rows > run_seq, null buffer with non-zero elems, and size_t overflow.
        assert(!voice_qnn::kv_pair_valid_rows_f16_finite(
            padded_kv.data(), heads_total, run_seq, run_seq + 1u, head_dim));
        assert(!voice_qnn::kv_pair_valid_rows_f16_finite(
            nullptr, heads_total, run_seq, valid_rows, head_dim));
        assert(!voice_qnn::kv_pair_valid_rows_f16_finite(
            padded_kv.data(), 2u, std::numeric_limits<size_t>::max(), 1u, 2u));
        assert(!voice_qnn::kv_pair_valid_rows_f16_finite(
            padded_kv.data(), std::numeric_limits<size_t>::max(), 4u, 1u, 256u));
        assert(voice_qnn::kv_pair_valid_rows_f16_finite(nullptr, heads_total, run_seq, 0u, head_dim));
    }

    // arch_enables_b4_sibling (Issue #213): skip B=4 by default on Hexagon v73 (SM8550),
    // allow explicit opt-in via VOICE_QNN_ALLOW_V73_B4=1, keep v75+ enabled unconditionally.
    {
        assert(!voice_qnn::arch_enables_b4_sibling(73u, nullptr));
        assert(!voice_qnn::arch_enables_b4_sibling(73u, ""));
        assert(!voice_qnn::arch_enables_b4_sibling(73u, "0"));
        assert(!voice_qnn::arch_enables_b4_sibling(73u, "false"));
        assert(!voice_qnn::arch_enables_b4_sibling(73u, "invalid"));
        assert(voice_qnn::arch_enables_b4_sibling(73u, "1"));
        assert(voice_qnn::arch_enables_b4_sibling(73u, "true"));
        assert(voice_qnn::arch_enables_b4_sibling(75u, nullptr));
        assert(voice_qnn::arch_enables_b4_sibling(75u, "0"));
        assert(voice_qnn::arch_enables_b4_sibling(79u, nullptr));
        assert(voice_qnn::arch_enables_b4_sibling(81u, nullptr));
        assert(voice_qnn::arch_enables_b4_sibling(85u, nullptr));
    }

    // kMaxBundleManifestBytes (64 KiB) exact boundary check for both manifest readers
    {
        static_assert(voice_qnn::kMaxBundleManifestBytes == 65536u, "bundle manifest cap must be 64 KiB");
        const std::string cdir = tmp + "/cap_64k";
        assert(::mkdir(cdir.c_str(), 0755) == 0);
        const std::string csg = "cap.sg", cctx = csg + ".ctx.onnx";
        write_file(cdir + "/" + cctx, make_epctx_onnx(1, "embedded", 10, "v2.48.40.260702151143"));
        const std::string csha = voice_qnn::sha256_file_hex(cdir + "/" + cctx);
        const std::string base =
            "{\"schema_version\":1,\"runtime_abi\":3,\"backend_id\":\"qnn\",\"target_tag\":\"qnn:v79\","
            "\"model_fp\":\"" + fp_hex + "\"," + copts_ok + ","
            "\"subgraphs\":{\"" + csg + "\":{\"files\":{\"" + cctx + "\":\"" + csha + "\"}}}}";
        assert(base.size() < voice_qnn::kMaxBundleManifestBytes);
        const std::string exact64k = base + std::string(voice_qnn::kMaxBundleManifestBytes - base.size(), ' ');
        assert(exact64k.size() == 65536u);
        write_file(cdir + "/accel_bundle_manifest.json", exact64k);
        std::string cerr;
        assert(voice_qnn::manifest_declares_subgraph(cdir, csg) == 1);
        assert(voice_qnn::verify_precompiled_bundle_manifest(cdir, fp, "qnn", "qnn:v79", csg, cctx, "", &cerr));

        const std::string over64k = exact64k + " ";
        assert(over64k.size() == 65537u);
        write_file(cdir + "/accel_bundle_manifest.json", over64k);
        assert(voice_qnn::manifest_declares_subgraph(cdir, csg) == -1);
        assert(!voice_qnn::verify_precompiled_bundle_manifest(cdir, fp, "qnn", "qnn:v79", csg, cctx, "", &cerr));
    }

    // Cleanup temp files
    std::error_code rm_ec;
    std::filesystem::remove_all(tmp, rm_ec);
    std::cout << "test_cache_identity: ALL PASSED (W8A16=" << id_w8a16_a << ", W8A8=" << id_w8a8
              << ", ext=" << id_ext << ")\n";
    return 0;
}
