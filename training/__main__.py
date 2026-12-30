"""Launch the training dashboard or an explicit motor-training subcommand."""
import sys

if __name__ == "__main__":
    args = sys.argv[1:]
    if not args or (args[0].startswith("-") and args[0] not in ("-h", "--help")):
        args.insert(0, "preview" if "--myodyssey" in args else "watch")
    if "--simple" in args:
        from .simple.app import main
        main([arg for arg in sys.argv[1:] if arg != "--simple"])
    else:
        from .miranda_motor.__main__ import main
        main(args)
