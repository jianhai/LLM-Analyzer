"""Compatibility entry point for the Chakra trace converter."""
# Direct execution from a checkout also needs the sibling adapter package.
if __name__ == "__main__" and not __package__:
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from genz_adapters.fix_chakra_traces import (
    convert_chakra_file, main, process_attr, process_chakra_node, required_type,
)

if __name__ == "__main__":
    main()
