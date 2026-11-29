from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
FRAMES = ROOT / 'reference-frames'
FIRST_SECOND = 507
WIDTH, HEIGHT = 380, 285
FONT = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 19)
HEADING = ImageFont.truetype('C:/Windows/Fonts/segoeuib.ttf', 26)


def make_contact(name, frame_indices, columns=4, notes=None):
    rows = (len(frame_indices) + columns - 1) // columns
    page = Image.new('RGB', (columns * (WIDTH + 12) + 12, rows * (HEIGHT + 38) + 70), 'white')
    draw = ImageDraw.Draw(page)
    draw.text((16, 12), 'White Shadows in the South Seas (1928) · Internet Archive print', fill='#161616', font=HEADING)
    for position, index in enumerate(frame_indices):
        row, col = divmod(position, columns)
        x = 12 + col * (WIDTH + 12)
        y = 56 + row * (HEIGHT + 38)
        shot = Image.open(FRAMES / f'ws_{index:04}.jpg').convert('RGB')
        shot.thumbnail((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        page.paste(shot, (x + (WIDTH - shot.width) // 2, y))
        seconds = FIRST_SECOND + index / 4
        timecode = f'{int(seconds // 60):02}:{seconds % 60:05.2f}'
        label = f'{timecode}  ·  {notes[index]}' if notes and index in notes else timecode
        draw.text((x, y + HEIGHT + 3), label, fill='#161616', font=FONT)
    page.save(ROOT / name)


if __name__ == '__main__':
    make_contact('shadows_boats.png', list(range(2, 32, 2)))
    make_contact('shadows_descent.png', list(range(32, 136, 8)))
    make_contact('shadows_reef.png', list(range(136, 200, 4)))
    evidence = {
        18: 'Splash beside canoe',
        28: 'Rope loop over seabed',
        80: 'Diver crossing the seabed',
        140: 'Pale branching coral',
        156: 'Diver reaches the reef',
        164: 'Intertitle describes clams',
    }
    make_contact('white_shadows_reference.png', list(evidence), 3, evidence)
