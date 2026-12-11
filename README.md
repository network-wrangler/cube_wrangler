# Cube Wrangler

Cube Wrangler provides utilities for bridging [Network Wrangler](https://network-wrangler.github.io/network_wrangler/) with [Bentley Cube](https://www.bentley.com/software/cube/) travel modeling software.

**Key capabilities:**
- Export Network Wrangler networks to Cube roadway format
- Export transit networks to Cube `.lin` format
- Convert Cube Log files to Project Cards
- Diff two Cube `.lin` files into a Project Card

## Requirements

Python 3.10+

## Installation

### User installation from source

For the latest code on GitHub `main`, install with Git available:

```bash
# Recommended with uv
uv add "cube-wrangler @ git+https://github.com/network-wrangler/cube_wrangler.git@main"

# Or with pip
pip install "cube-wrangler @ git+https://github.com/network-wrangler/cube_wrangler.git@main"
```

### User installation from official release

For the official release on PyPI [![PyPI version](https://img.shields.io/pypi/v/cube-wrangler)](https://pypi.org/project/cube-wrangler/), which can be behind the latest code changes, use the following to install:

```bash
uv add cube-wrangler
# Or: pip install cube-wrangler
```

### Developer installation from source

```bash
git clone https://github.com/network-wrangler/cube_wrangler
cd cube_wrangler
uv sync
```

## Documentation

Full documentation at <https://network-wrangler.github.io/cube_wrangler/>
