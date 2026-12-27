fn main() {
    println!("cargo:rerun-if-changed=objc/coreml_bridge.h");
    println!("cargo:rerun-if-changed=objc/coreml_bridge.mm");

    #[cfg(target_vendor = "apple")]
    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        cc::Build::new()
            .cpp(true)
            .file("objc/coreml_bridge.mm")
            .include("objc")
            .flag("-fobjc-arc")
            .flag("-std=c++17")
            .opt_level(3)
            .compile("voice_apple_coreml_objc");

        println!("cargo:rustc-link-lib=framework=CoreML");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
