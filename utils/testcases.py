def get_testcases(name: str) -> str:
    with open(f"testcases/{name}.txt", "r") as f:
        contents = f.read()
    return contents