import fitz
for name in ('casualty-index', 'eveningchronicle', 'ecology2022'):
    with fitz.open(name + '.pdf') as pdf:
        print(name,len(pdf))
        if name == 'casualty-index':
            for i in (0, 10, 145, 148):
                print(i+1, repr(pdf[i].get_text()[:1400]))
        for page in pdf:
            text = page.get_text()
            if '91519' in text and name == 'casualty-index' or 'Machias schooner' in text or name == 'ecology2022' and ('30 m long' in text or 'data availab' in text.lower()):
                print(page.number+1, repr(text[:170]))
