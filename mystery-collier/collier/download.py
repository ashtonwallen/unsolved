import concurrent.futures, pathlib, requests
items = {
    "casualty-index": "https://internationalmaritimelibrary.org/wp-content/uploads/2024/03/Chronological_Disasters-compressed.pdf",
    "lloyds1908": "https://lloyds-production.s3.amazonaws.com/_file/general/1908-casualty-returns.pdf",
    "eveningchronicle": "https://dai.mun.ca/pdfs/evechronicle/EveningChronicle19090105.pdf",
    "register1908": "https://gloucester-ma.gov/DocumentCenter/View/4715/1908",
    "ecology2022": "https://repository.library.noaa.gov/view/noaa/64395/noaa_64395_DS1.pdf",
}
def download(item):
    name, url = item
    path = pathlib.Path(name + ".pdf")
    if not path.exists():
        response = requests.get(url, timeout=45)
        print(name, response.status_code, len(response.content), flush=True)
        response.raise_for_status()
        if not response.content.startswith(b"%PDF"):
            raise ValueError("Non-PDF response")
        path.write_bytes(response.content)
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
    jobs = [pool.submit(download, item) for item in items.items()]
    for future in jobs:
        try:
            future.result()
        except Exception as error:
            print(error)
