//! Native CUDA modules live beside the executable. A different GPU or PTX
//! revision automatically uses the original embedded code.
use cuda_core::{Context, Module};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::Arc,
};

fn source(ptx: &[u8]) -> &[u8] {
    ptx.strip_suffix(&[0]).unwrap_or(ptx)
}

fn key(ptx: &[u8]) -> String {
    format!("{:x}", Sha256::digest(source(ptx)))
}

/// Export without opening a GPU, including the small post-processing module.
pub(crate) fn export(dir: &Path) -> anyhow::Result<()> {
    let slots = super::kernel_slots().map_err(anyhow::Error::msg)?;
    anyhow::ensure!(
        slots.iter().any(|slot| slot
            .bundle
            .bundle()
            .entries
            .iter()
            .any(|entry| entry.symbol == "adapt")),
        "Missing CUDA world module"
    );
    fs::create_dir(dir)?;
    for slot in slots {
        let module = slot.bundle;
        let ptx = module
            .payload(cuda_core::embedded::ArtifactPayloadKind::Ptx)
            .ok_or_else(|| anyhow::anyhow!("Missing PTX for {}", module.name()))?;
        fs::write(dir.join(format!("{}.ptx", key(ptx))), source(ptx))?;
    }
    fs::write(dir.join("post.ptx"), super::POST_PTX)?;
    Ok(())
}

fn path_for(exe: &Path, sm: (i32, i32), ptx: &[u8]) -> PathBuf {
    exe.with_extension("cuda")
        .join(format!("sm_{}{}", sm.0, sm.1))
        .join(format!("{}.cubin", key(ptx)))
}

fn read_image(path: &Path) -> std::io::Result<Vec<u8>> {
    let bytes = fs::read(path)?;
    if !bytes.starts_with(b"\x7fELF")
        || fs::read(path.with_extension("sha256"))? != Sha256::digest(&bytes)[..]
    {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid cubin or digest",
        ));
    }
    Ok(bytes)
}

/// In strict mode a failed native load must fail verification before starting JIT.
pub(super) fn load(ctx: &Arc<Context>, name: &str, ptx: &[u8]) -> Result<Arc<Module>, String> {
    let native = || -> Result<Arc<Module>, String> {
        let exe = std::env::current_exe().map_err(|e| e.to_string())?;
        let sm = ctx.compute_capability().map_err(|e| format!("{e:?}"))?;
        let path = path_for(&exe, sm, ptx);
        let bytes = read_image(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let module = ctx
            .load_module_from_image(&bytes)
            .map_err(|e| format!("{e:?}"))?;
        log::info!("CUDA {name} loaded native sm_{}{} cubin", sm.0, sm.1);
        Ok(module)
    };
    match native() {
        Ok(module) => Ok(module),
        Err(err) if require_native() => Err(format!("CUDA {name} requires a native image: {err}")),
        Err(err) => {
            log::warn!("CUDA {name} using embedded PTX ({err})");
            ctx.load_module_from_image(ptx)
                .map_err(|e| format!("{e:?}"))
        }
    }
}

pub(crate) fn require_native() -> bool {
    std::env::var_os("WARPBRO_REQUIRE_CUBIN").is_some_and(|v| v == "1")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_image_identity_includes_source_and_device() {
        let exe = Path::new("WarpBro.exe");
        let path = path_for(exe, (8, 6), b"abc");
        assert_eq!(path, path_for(Path::new("WarpBro"), (8, 6), b"abc\0"));
        assert_ne!(path, path_for(exe, (8, 9), b"abc"));
        assert_ne!(path, path_for(exe, (8, 6), b"abcd"));
    }
}
