import pytest

from finch.codegen.mlir_codegen import mlir


@pytest.mark.parametrize(
    "relative_path",
    ["Library/bin/libomp.dll", "lib/libomp.dylib", "lib/libomp.so", "lib/libomp.so.5"],
)
def test_openmp_library_from_environment(tmp_path, monkeypatch, relative_path):
    library = tmp_path / relative_path
    library.parent.mkdir(parents=True)
    library.touch()
    monkeypatch.setattr(mlir.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(mlir, "find_library", lambda name: None)
    assert mlir._find_openmp_library() == str(library)


def test_openmp_library_system_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr(mlir.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(
        mlir, "find_library", lambda name: "libomp.dll" if name == "libomp" else None
    )
    assert mlir._find_openmp_library() == "libomp.dll"


def test_openmp_library_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(mlir.sys, "prefix", str(tmp_path))
    monkeypatch.setattr(mlir, "find_library", lambda name: None)
    with pytest.raises(RuntimeError, match="requires the LLVM OpenMP runtime"):
        mlir._find_openmp_library()
