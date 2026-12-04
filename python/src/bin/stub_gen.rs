//! Write the compiled module's typed stubs, one `<module>.pyi` per Python
//! module, into the directory given as the only argument. They are the input
//! of `tools/generate_stubs.py`, which writes the package's public stubs.

use std::io::Write;

fn main() -> pyo3_stub_gen::Result<()> {
    let out = std::env::args().nth(1).expect("usage: stub_gen <output directory>");
    std::fs::create_dir_all(&out)?;
    let info = _geopyv_dev::stub_info()?;
    for (name, module) in &info.modules {
        let mut f = std::fs::File::create(std::path::Path::new(&out).join(format!("{name}.pyi")))?;
        write!(f, "{module}")?;
    }
    Ok(())
}
