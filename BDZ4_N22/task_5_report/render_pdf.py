"""python -m task_5_report.render_pdf — PDF из HTML-отчёта."""
from pathlib import Path
from lxml import html, etree
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, PageBreak, Table, TableStyle, Image, Spacer
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfbase import pdfmetrics
from matplotlib import get_data_path

fonts = Path(get_data_path()) / 'fonts' / 'ttf'
for name, filename in [('Deja','DejaVuSans.ttf'),('DejaB','DejaVuSans-Bold.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/filename)))
pdfmetrics.registerFontFamily('Deja',normal='Deja',bold='DejaB')
ROOT = Path(__file__).resolve().parent
root=html.fromstring((ROOT / 'report.html').read_text())
story=[]
for index, section in enumerate(root.xpath('//section')):
    if index:
        story.append(PageBreak())
    for element in section:
        tag=element.tag
        if tag=='table':
            rows=[[cell.text_content() for cell in row] for row in element.iter('tr')]
            table=Table(rows,hAlign='LEFT')
            table.setStyle(TableStyle([
                ('FONTNAME',(0,0),(-1,-1),'Deja'),('FONTNAME',(0,0),(-1,0),'DejaB'),
                ('FONTSIZE',(0,0),(-1,-1),8.5),('LEADING',(0,0),(-1,-1),10),
                ('TOPPADDING',(0,0),(-1,-1),2),('BOTTOMPADDING',(0,0),(-1,-1),2),
                ('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dcebec')),
                ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f2f6f7')])]))
            story.extend([table,Spacer(1,5)])
        elif tag=='img':
            figure=Image(str(ROOT / element.get('src').replace('.svg','.png')))
            figure.drawHeight=475*figure.imageHeight/figure.imageWidth
            figure.drawWidth=475
            story.append(figure)
        else:
            size={'h2':15,'h1':22,'small':9}.get(tag,10)
            style=ParagraphStyle(tag,fontName='DejaB' if tag in ('h1','h2') else 'Deja',
                                 fontSize=size,leading=size*1.35,spaceAfter=7,textColor=colors.HexColor('#153140'))
            markup=(element.text or '')+''.join(etree.tostring(c,encoding='unicode') for c in element)
            story.append(Paragraph(markup,style))
doc=SimpleDocTemplate(str(ROOT / 'BDZ4_N22.pdf'),pagesize=A4,leftMargin=48,rightMargin=48,
                      topMargin=36,bottomMargin=30,title='БДЗ-4 · N = 22')
doc.build(story)
