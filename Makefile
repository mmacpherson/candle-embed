default: test

.PHONY: lint test check-dist release-check

lint:
	cargo fmt --all -- --check
	cargo clippy --all-targets -- -D warnings

test:
	uvx maturin build --release --out wheels
	uv run --isolated --no-project --with wheels/*.whl --with pytest pytest tests/

check-dist:
	rm -rf dist
	uvx maturin sdist --out dist
	uvx twine check --strict dist/*.tar.gz
	uv run --isolated --no-project --with dist/*.tar.gz --with pytest pytest tests/

REF = main
release-check:
	scripts/release_check.sh $(REF)
