from bs4 import BeautifulSoup, Comment
import ssl
from ssl import SSLContext
import urllib.request as urllib
from urllib.error import URLError
import sys
import re
import unicodedata
import certifi


class WebCrawler:
    def __init__(self, context: SSLContext = None, allow_insecure_fallback: bool = True):
        if context is None:
            self.context = ssl.create_default_context(cafile=certifi.where())
        else:
            self.context = context
        self.allow_insecure_fallback = allow_insecure_fallback
        self.noise_tag = [
            "script", "style", "noscript", "iframe",
            "svg", "canvas", "meta", "link", "form"
        ]

    def crawl(self, url:str):
        # Create request with User-Agent header
        req = urllib.Request(
            url,
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        )
        # Get raw html
        try:
            with urllib.urlopen(
                req,
                context=self.context,
            ) as response:
                html_doc = response.read()
        except URLError as exc:
            reason_text = str(getattr(exc, "reason", exc))
            if self.allow_insecure_fallback and "CERTIFICATE_VERIFY_FAILED" in reason_text:
                # Some public sites have broken cert chains on local environments.
                # Retry once with insecure SSL context so crawling can continue.
                with urllib.urlopen(req, context=ssl._create_unverified_context()) as response:
                    html_doc = response.read()
            else:
                raise RuntimeError(
                    "Failed to fetch URL due to SSL/network issue. "
                    "Verify your network and certificate trust store."
                ) from exc
        soup = BeautifulSoup(html_doc, 'html.parser')
        # Remove noise tag
        for tag in soup(self.noise_tag):
            tag.decompose()
        # Remove commonent
        for c in soup.find_all(string=lambda t: isinstance(t, Comment)):
            c.extract()
        #Remove hidden element
        hidden_pattern = re.compile(
            r"display\s*:\s*none|"
            r"visibility\s*:\s*hidden|"
            r"opacity\s*:\s*0",
            re.I
        )
        for tag in soup.find_all(style=True):
            
            if tag.attrs is None:
                continue
            
            if tag.get("style") and hidden_pattern.search(tag.get("style")):
                tag.decompose()
                continue
                
            if (tag.has_attr("hidden") or tag.get("aria-hidden") == "true"):
                tag.decompose()
                continue
            
            classes = " ".join(tag.get("class", []))
            if re.search(r"hidden|d-none|sr-only|visually-hidden", classes, re.I):
                tag.decompose()
                continue
        # Normalize structure
        for br in soup.find_all("br"):
            br.replace_with("\n")

        for p in soup.find_all("p"):
            p.append("\n")
        # Just keep semantic tag
        ALLOWED = ["p", "h1", "h2", "h3", "li", "ul", "ol", "span"]

        for tag in soup.find_all(True):
            if tag.name not in ALLOWED:
                tag.unwrap()  
        # Remove navigation blocks
        # Ignore headers/footers
        # Drop cookie banners
        # Remove ads
        for div in soup.select(".nav, .footer, .ads"):
            div.decompose()
        # Get text
        text = soup.get_text(separator=" ", strip=True)
        text = re.sub(r"\s+", " ", text)

        text = unicodedata.normalize("NFKC", text)

        return text
    
# if __name__=='__main__':
#     file_out = './RawData/domain_raw_1.txt'
#     OUT = open(file_out, 'w')
#     URL = 'https://moh.gov.vn/tin-lien-quan/-/asset_publisher/vjYyM7O9aWnX/content/6-benh-uong-ho-hap-thuong-gap-khi-thoi-tiet-chuyen-lanh'
#     context = ssl.SSLContext(ssl.PROTOCOL_TLSv1_2) 
#     context.set_ciphers('DEFAULT@SECLEVEL=1') 
#     sys.stdout = OUT
#     print(WebCrawler(context=context).crawl(URL))

