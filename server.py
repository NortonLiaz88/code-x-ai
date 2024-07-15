import uvicorn

if __name__ == "__main__":
    host = "localhost"
    port = 8014
    uvicorn.run("main:app", host=host, port=port)
