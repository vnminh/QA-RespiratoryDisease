from crawler import WebCrawler
from nlper import NLPer
import ssl

LIST_DOMAIN = [
    r'https://moh.gov.vn/tin-lien-quan/-/asset_publisher/vjYyM7O9aWnX/content/6-benh-uong-ho-hap-thuong-gap-khi-thoi-tiet-chuyen-lanh',
    r'https://vnvc.vn/benh-ve-duong-ho-hap/',
]
DATA = './Data'
context = ssl.SSLContext(ssl.PROTOCOL_TLSv1_2) 
context.set_ciphers('DEFAULT@SECLEVEL=1') 
crawler = WebCrawler(context=context)
nlper = NLPer()

for id, domain in enumerate(LIST_DOMAIN):
    # CRAWL
    
    file_raw = f'{DATA}/raw_{id}.txt'
    file_processed = f'{DATA}/processed_{id}.txt'
    image = f'{DATA}/statiscal_{id}.png'
    with open(file_raw, 'w') as out:
        crawled_data = crawler.crawl(domain)
        out.write(crawled_data)
    
    nlper.preprocess(file_raw, file_processed)
    nlper.plot_statiscal(save_path=image)