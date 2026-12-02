class PostModeType:
    """Post-update mode value class representing a concrete post mode."""
    def __init__(self, name: str) -> None:
        if not isinstance(name, str):
            raise TypeError(f"name must be str, got: {type(name)}")
        self.name = name

    def __repr__(self) -> str:
        return f"PostModeType('{self.name}')"

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        if self is other:
            return True
        if not isinstance(other, PostModeType):
            raise TypeError(f"Cannot compare PostModeType with {type(other)}")
        return self.name == other.name

    def __hash__(self) -> int:
        return hash(self.name)


class PostMode:
    """Whether a post-update datamove advances the UB address it was given.

    Both modes move the same ``stride`` elements. ``UPDATE`` additionally
    advances the address by ``stride`` so the next call continues where this one
    stopped; ``NORMAL`` leaves the address alone. The names are the AscendC
    ``PostLiteral`` enumerators verbatim, so codegen renders ``.name`` directly.
    """
    NORMAL = PostModeType("POST_MODE_NORMAL")
    UPDATE = PostModeType("POST_MODE_UPDATE")
