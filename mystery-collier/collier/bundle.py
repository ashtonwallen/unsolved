from pathlib import Path
import zipfile
import pymupdf
root=Path(__file__).resolve().parent
out=root.parents[1]/'outputs'/'mystery-collier-evidence.zip'
with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
    for name in ('README.txt','bathy_depth.py','bathy_check.json','sweep_index.py','casualty-screen.csv'):
        archive.write(root/name,name)
    for source,pg,destination in (
        ('merchant1908.pdf',110,'us-register-1908-p102.pdf'),
        ('merchant1909.pdf',397,'us-casualties-1909-p389.pdf'),
        ('lloyds1908.pdf',29,'lloyds-1908-oct-dec-p9.pdf'),
        ('eveningchronicle.pdf',4,'evening-chronicle-1909-01-05-p4.pdf'),
        ('merchant1911.pdf',419,'us-casualties-1911-p411.pdf'),
    ):
        with pymupdf.open(root/source) as original, pymupdf.open() as extract:
            extract.insert_pdf(original,from_page=pg-1,to_page=pg-1)
            archive.writestr('primary-records/'+destination,extract.tobytes())
with zipfile.ZipFile(out) as archive:
    if archive.testzip() is not None or len(archive.namelist())!=10:
        raise RuntimeError('Incomplete evidence archive')
print(out.name,out.stat().st_size,'bytes')
