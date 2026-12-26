def cls(s: str) -> list[bool]:
    return [
        s.isalpha(), s.isdigit(), s.isdecimal(), s.isnumeric(), s.isalnum(),
        s.isupper(), s.islower(), s.isspace(),
    ]


def conv(s: str) -> list[str]:
    return [s.upper(), s.lower(), s.title(), s.capitalize(), s.swapcase(), repr(s)]
