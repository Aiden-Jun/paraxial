"""Countries and places that signs give away, worked out without any model or network."""

import re
from collections.abc import Iterable

from pydantic import BaseModel

from ..geo import distance_km
from ..records import SceneItem, TextLine
from ..verify import ADDRESS_END, GENERIC, _is_chain


class Hint(BaseModel):
    codes: set[str]  # any of these countries
    text: str  # the sign it came from
    reason: str
    strength: float  # 0 to 1
    against: float = 0.7  # how much of the strength counts against every other country


# --- Countries ---

# Country code, phone code, name.
COUNTRIES = {code: (phone, name) for code, phone, name in (row.split(" ", 2) for row in """
AE 971 United Arab Emirates|AL 355 Albania|AM 374 Armenia|AO 244 Angola|AR 54 Argentina|AT 43 Austria|AU 61 Australia
AZ 994 Azerbaijan|BA 387 Bosnia and Herzegovina|BD 880 Bangladesh|BE 32 Belgium|BG 359 Bulgaria|BH 973 Bahrain|BO 591 Bolivia
BR 55 Brazil|BY 375 Belarus|CH 41 Switzerland|CI 225 Ivory Coast|CL 56 Chile|CM 237 Cameroon|CN 86 China|CO 57 Colombia
CR 506 Costa Rica|CU 53 Cuba|CY 357 Cyprus|CZ 420 Czechia|DE 49 Germany|DK 45 Denmark|DZ 213 Algeria|EC 593 Ecuador
EE 372 Estonia|EG 20 Egypt|ES 34 Spain|ET 251 Ethiopia|FI 358 Finland|FJ 679 Fiji|FR 33 France|GB 44 United Kingdom
GE 995 Georgia|GH 233 Ghana|GR 30 Greece|GT 502 Guatemala|HK 852 Hong Kong|HN 504 Honduras|HR 385 Croatia|HU 36 Hungary
ID 62 Indonesia|IE 353 Ireland|IL 972 Israel|IN 91 India|IQ 964 Iraq|IR 98 Iran|IS 354 Iceland|IT 39 Italy|JO 962 Jordan
JP 81 Japan|KE 254 Kenya|KH 855 Cambodia|KR 82 South Korea|KW 965 Kuwait|LA 856 Laos|LB 961 Lebanon|LK 94 Sri Lanka
LT 370 Lithuania|LU 352 Luxembourg|LV 371 Latvia|MA 212 Morocco|MD 373 Moldova|ME 382 Montenegro|MK 389 North Macedonia
MM 95 Myanmar|MN 976 Mongolia|MO 853 Macao|MT 356 Malta|MV 960 Maldives|MX 52 Mexico|MY 60 Malaysia|MZ 258 Mozambique
NA 264 Namibia|NG 234 Nigeria|NI 505 Nicaragua|NL 31 Netherlands|NO 47 Norway|NP 977 Nepal|NZ 64 New Zealand|OM 968 Oman
PA 507 Panama|PE 51 Peru|PH 63 Philippines|PK 92 Pakistan|PL 48 Poland|PT 351 Portugal|PY 595 Paraguay|QA 974 Qatar
RO 40 Romania|RS 381 Serbia|RU 7 Russia|RW 250 Rwanda|SA 966 Saudi Arabia|SE 46 Sweden|SG 65 Singapore|SI 386 Slovenia
SK 421 Slovakia|SN 221 Senegal|SV 503 El Salvador|TH 66 Thailand|TN 216 Tunisia|TR 90 Turkey|TW 886 Taiwan|TZ 255 Tanzania
UA 380 Ukraine|UG 256 Uganda|US 1 United States|UY 598 Uruguay|UZ 998 Uzbekistan|VE 58 Venezuela|VN 84 Vietnam
ZA 27 South Africa|ZM 260 Zambia|ZW 263 Zimbabwe""".strip().replace("\n", "|").split("|"))}
BY_PHONE = {phone: code for code, (phone, _) in COUNTRIES.items()}
# Endings sold worldwide say nothing about where a sign is.
DOMAINS = {code.lower(): code for code in COUNTRIES if code not in {"AM", "CO", "LA", "ME", "GB"}} | {"uk": "GB"}
WORDS = {"at", "be", "in", "is", "it", "my", "no", "us", "es", "se", "ma", "pa", "si", "mo", "do", "ca"}
SHORT_LINKS = {"youtu", "goo", "bit"}
PHONE = re.compile(r"(?<![\w.,:+])(\+|00)\s?((?:\(?\d+\)?[\s./-]{0,2}){2,})(?![\d%])")
US_PHONE = re.compile(r"(?<![\d+])\([2-9]\d\d\) ?[2-9]\d\d[- ]\d{4}(?!\d)")
SITE = re.compile(r"(?<![\w.-])(https?://|www\.|[\w.+-]+@)?((?:[a-z0-9-]+\.)+)([a-z]{2})(?![\w@-]|\.\w)")
SECOND = re.compile(r"(?:^|\.)(?:co|com|org|net|gov|gob|gouv|go|or|ne|ac|edu)\.$")
AMOUNT = r"\d[\d.,]*"
MONEY = [  # pattern, countries, what to call it
    *((rf"(?<![A-Za-z]){re.escape(sign)} ?{AMOUNT}", codes, sign) for sign, codes in {
        "NT$": "TW", "HK$": "HK", "S$": "SG", "R$": "BR", "A$": "AU", "AU$": "AU", "NZ$": "NZ", "CA$": "CA"}.items()),
    *((rf"{sign} ?{AMOUNT}|\d ?{sign}", codes, sign) for sign, codes in {
        "₩": "KR", "₫": "VN", "฿": "TH", "₹": "IN", "₺": "TR", "₴": "UA", "₪": "IL", "₱": "PH", "₽": "RU", "₦": "NG", "₸": "KZ"}.items()),
    (r"(?<![A-Za-z])NT[.,S] ?[1-9]\d", "TW", "NT$"),  # how text recognition tends to read NT$
    (r"\d ?円", "JP", "円"), (r"\d,?\d{3} ?원", "KR", "원"), (r"\d ?zł\b", "PL", "zł"), (r"\d ?(?:,-)? ?Kč", "CZ", "Kč"),
    (r"\d[ .]\d{3} ?Ft\b", "HU", "Ft"), (r"(?<![A-Za-z])RM ?\d+[.,]\d\d\b", "MY", "RM"),
    (r"(?<![A-Za-z])Rp\.? ?\d[\d.,]{3,}", "ID", "Rp"), (r"\d ?元", "CN TW HK MO", "元"),
    (rf"£ ?{AMOUNT}", "GB", "£"),
    (rf"€ ?{AMOUNT}|\d ?€", "AT BE BG CY DE EE ES FI FR GR HR IE IT LT LU LV ME MT NL PT SI SK", "€"),
]
WEAK_MONEY = {"£": .6, "元": .5, "€": .4}
STATES = set("""AL AK AZ AR CA CO CT DE FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY NC ND OH
OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY DC""".split())
ADDRESSES = [
    (r"〒 ?\d{3}-?\d{4}", "JP", "This is a Japanese postcode", .9), (r"\d丁目|\d番地", "JP", "This is a Japanese address", .8),
    (r"\bCEP:? ?\d{5}-\d{3}\b", "BR", "This is a Brazilian postcode", .8),
    (rf"\b(?:{'|'.join(sorted(STATES))}) \d{{5}}(?:-\d{{4}})?\b(?! ?(?:km|mi|m)\b)", "US", "This is a US state and ZIP code", .7),
    # Not "B1 2ND FLOOR"
    (r"\b[A-PR-UWYZ][A-HK-Y]?\d[A-Z\d]? \d(?!ST\b|ND\b|RD\b|TH\b)[ABD-HJLNP-UW-Z]{2}\b", "GB", "This is a UK postcode", .6),
    (r"\b[ABCEGHJ-NPRSTVXY]\d[A-Z] \d[A-Z]\d\b", "CA", "This is a Canadian postcode", .6),
]


# Characters written one way in Taiwan, Hong Kong and Macao, another in mainland China, and a third in Japan.
TRADITIONAL = set("""灣國學會體廣鐵獨譯變續戀歡權觀應對圖號樓臺舊價醫藥鹽壽麵雞燒爐豐產營點髮發檯們這嗎廳處與寶氣賣讀區縣鄉帶擔滿條團
藝傳兩參齒榮勞濟繪將單從來歲專畫樂轉銳鋪檢險顯實驗關隨雜靜""") - {"\n"}
SIMPLIFIED = set("""门车东龙饭馆鱼鸡这们电业务园乐药华银钱铁阳阴书买卖长张开关风飞鸟马语说话请设计认证让议记讯调贸费资质购货际陈陆队险难
项顺预领题额饮饼饺妇烧丽兰见规视级红纸线经结给绿网罗职联节苏荣运进远连选邮链锅镇闭问间闻阅顾验鲜广为头实宾币师带应库厅厂汤济热爱""") - {"\n"}
KANA_OR_HANGUL = re.compile("[\u3040-\u30ff\uac00-\ud7af]")


def _name(code: str) -> str:
    return ("the " if code in ("AE", "GB", "NL", "PH", "US") else "") + COUNTRIES[code][1]


NAMES = {code: _name(code) for code in COUNTRIES} | {"CA": "Canada", "KZ": "Kazakhstan"}


def country_hints(lines: list[TextLine], items: Iterable[SceneItem] = (), brands=None) -> list[Hint]:
    """Names the vision model read (items) count only for prices, brands and the style of Chinese."""
    signs = [line.text for line in lines]
    names = [i.name for i in items if i.kind in ("landmark", "business")]
    found, money = _chinese(signs + names), []
    for text in signs:
        found += _phones(text) + _sites(text)
        for pattern, code, reason, strength in ADDRESSES:
            if re.search(pattern, text):
                found.append(Hint(codes={code}, text=text, reason=reason, strength=strength))
    for text in signs + names:
        for pattern, codes, sign in MONEY:
            if re.search(pattern, text):
                where = _name(codes) if codes in COUNTRIES else "Kazakhstan" if codes == "KZ" else "several countries"
                money.append(Hint(codes=set(codes.split()), text=text, reason=f"Prices in {sign} are used in {where}",
                                  strength=WEAK_MONEY.get(sign, .8)))
    if len({h.reason for h in money}) < 3:  # more than that is an exchange office
        found += money
    if brands is not None:
        found += _brands(signs + names, brands, found)
    best: dict[str, Hint] = {}
    for hint in found:
        if hint.reason not in best or hint.strength > best[hint.reason].strength:
            best[hint.reason] = hint
    return sorted(best.values(), key=lambda h: -h.strength)


MOST_COUNTRIES = 10  # a brand found in more says little


def _brands(texts: list[str], brands, others: list[Hint]) -> list[Hint]:
    """Shops of one brand share a reason, so they end up as one hint.

    One Latin word, such as "Lucy", may be anyone's name, so it only backs up another sign.
    """
    sure, unsure = [], []
    for text in texts:
        brand = brands.find(text)
        if brand is None or not brand.codes or len(brand.codes) > MOST_COUNTRIES:
            continue
        known = sorted(NAMES.get(c, c) for c in brand.codes)
        where = f"{len(known)} countries" if len(known) > 3 else " and ".join(filter(None, (", ".join(known[:-1]), known[-1])))
        (sure if " " in text.strip() or NOT_LATIN.search(text) else unsure).append(Hint(
            codes=brand.codes, text=text, reason=f"{brand.name} is a brand found mostly in {where}",
            strength=round(.6 / len(known) ** .5, 2), against=.2))
    return sure + [h for h in unsure if any(h.codes & o.codes for o in others + sure)]


def _chinese(texts: list[str]) -> list[Hint]:
    texts = [t for t in texts if not KANA_OR_HANGUL.search(t)]
    old, new = (set("".join(texts)) & style for style in (TRADITIONAL, SIMPLIFIED))
    for mine, other, codes, style in ((old, new, {"TW", "HK", "MO"}, "Traditional"), (new, old, {"CN", "SG", "MY"}, "Simplified")):
        if len(mine) >= 2 and len(mine) >= 4 * len(other):
            where = "Taiwan, Hong Kong and Macao" if mine is old else "mainland China, Singapore and Malaysia"
            return [Hint(codes=codes, text=max(texts, key=lambda t: len(mine & set(t))), strength=.5 if len(mine) >= 3 else .35,
                         reason=f"{style} Chinese characters are usual in {where}")]
    return []


def _phones(text: str) -> list[Hint]:
    out = []
    for prefix, number in PHONE.findall(text):
        digits = re.sub(r"\D", "", number.replace("(0)", ""))
        size = next((n for n in (3, 2, 1) if digits[:n] in BY_PHONE), 0)
        rest = digits[size:]
        if not size or not 9 <= len(digits) <= 14 or rest.startswith("00") or len(set(rest)) < 3:
            continue
        code, phone = BY_PHONE[digits[:size]], digits[:size]
        codes, whose = {code}, _name(code)
        if phone == "1":
            if len(rest) != 10 or rest[0] in "01" or rest[3] in "01":
                continue
            codes, whose = {"US", "CA"}, "the US or Canada"
        elif phone == "7" and rest[0] in "67":
            codes, whose = {"KZ"}, "Kazakhstan"
        out.append(Hint(codes=codes, text=text, reason=f"Phone code +{phone} is for {whose}",
                        strength=.85 if prefix == "+" else .6))
    if US_PHONE.search(text):
        out.append(Hint(codes={"US", "CA", "MX", "DO", "PR"}, text=text,
                        reason="Phone number is written the North American way", strength=.4))
    return out


def _sites(text: str) -> list[Hint]:
    line = text.lower()
    if end := ADDRESS_END.fullmatch(line):
        line = f"name.{end[0].strip(' .')}"
    if "www" in line or "@" in line:  # text recognition often adds spaces around the dots
        line = re.sub(r"\s*([.@])\s*(?=[a-z0-9])", r"\1", line)
    out = []
    for start, host, ending in SITE.findall(line):
        code, second = DOMAINS.get(ending), bool(SECOND.search(host))
        name = SECOND.sub("", host).strip(".").split(".")[-1]
        # Without www or @, "St.No" and "Co.In" look like sites too.
        sure = start or (second and len(name) > 2) or (len(name) >= 4 and ending not in WORDS)
        if code and sure and name not in SHORT_LINKS and re.search("[a-z]", name):
            out.append(Hint(codes={code}, text=text, strength=.8 if second or start else .6,
                            reason=f"Web addresses ending in .{ending} are for {_name(code)}"))
    return out


# --- Places ---

MAX_PLACES = 5
NEAR_KM = 80  # towns listed on one direction sign
# Also makers or the cities that fashion labels print under their names.
BRANDS = set("""l'oréal sapporo boston phoenix columbia lincoln santander paris london milano milan kawasaki yokohama roma rome tokyo
berlin new\u00a0york vichy evian philadelphia buffalo hollywood houston dallas madison austin tommy corona modelo
nokia toyota manila havana panama sharp vittel cognac champagne cheddar parma""".replace("\u00a0", "_").split())
# Words on signs that are also names of towns.
COMMON = GENERIC | set("""sale nice bath reading mobile orange split cork bar salon tours of police hell victoria push pull
enter men women ladies gents only free new old super mini max best good time one two three four five first gold silver
royal king queen prince crown star sun moon sky sea river lake hill valley forest garden gardens home house center
centre central centro center plaza place square tower bridge castle palace museum library hall court mall
fashion beauty style hair nails spa gym fit fitness sport sports golf club casino cinema theatre theater music
books toys shoes fish meat grill burger chicken noodle noodles rice ramen sushi curry kebab doner bakery bread cake
ice cream juice water milk wine beer pub inn lodge hostel motel rooms rent hire car cars auto moto moped bike tires
repair service services info information tickets ticket office police fire ambulance hospital clinic doctor dental
north south east west northern southern eastern western upper lower left right up down slow go no yes please
thank you welcome hello love life peace hope union liberty liberation independence republic national international
global world euro dollar cash card money change exchange gold lotto post mail phone internet wifi computer
apotheke backerei bäckerei metzgerei bahnhof ausgang eingang rathaus kirche markt platz strasse straße
sortie entree entrée boulangerie patisserie pâtisserie pharmacie tabac mairie poste gare rue avenue place bon marche
salida entrada farmacia panaderia panadería tienda calle playa sol luna casa grande rosa blanca santa san
uscita ingresso farmacia panificio pizzeria gelateria tabacchi via piazza duomo bella
apteka sklep kantor lekarna ulica otel eczane berber market kasap lokanta cadde
warung toko apotek jalan soi thai china india indian italian french greek turkish kiwi java mango banana lemon
peach olive bell hope faith grace angel angels rose lily daisy ruby pearl diamond jasmine smith jones martin taylor
wilson jackson washington lincoln hamilton marshall douglas warren henderson franklin florence sofia aurora verona
siena alma nova carmen lola clinton chester stanley preston jordan israel chelsea kent logan carter""".split())
TOWN_CUES = re.compile(r"""\b(?:welcome\ to|city\ of|town\ of|village\ of|municipality\ of|county\ of|bienvenue\ (?:à|a)
    |ville\ de|mairie\ de|commune\ de|willkommen\ in|stadt|gemeinde|landeshauptstadt|bienvenidos?\ a|ayuntamiento\ de
    |ajuntament\ de|municipio\ de|benvenuti\ (?:a|ad)|comune\ di|citt(?:à|a)\ di|bem[- ]vindos?\ a|prefeitura\ de
    |c(?:â|a)mara\ municipal\ de|welkom\ in|gemeente|välkommen\ till|velkommen\ til|witamy\ w|miasto)\ +(?:the\ city\ of\ )?(.+)""", re.I | re.X)
PLACE_CUES = [re.compile(p, re.I) for p in (
    r"^(.+?) (?:main station|central station|railway station|train station|city hall|town hall|police dep(?:artmen)?t|police"
    r"|fire dep(?:artmen)?t|public library|city council|international airport|airport|hauptbahnhof|hbf|rathaus)\b",
    r"^(?:gare de|estación de|estacion de|stazione di|university of|universität|université de|universidad de|università di) (.+)")]
ZIPPED = re.compile(rf"([A-Za-z .'-]{{3,30}}) ({'|'.join(sorted(STATES))}),? \d{{5}}\b")
PROVINCES = dict(AB="01", BC="02", MB="03", NB="04", NL="05", NS="07", ON="08", PE="09", QC="10", SK="11")
SCRIPT = re.compile("[\u3400-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
# City, prefecture and station endings, but not the word for a market or a citizen.
ENDINGS = re.compile("(?:特別市|광역시|특별시|市(?![場场民内])|縣|县|県|府|都|駅|車站|车站|火車站|站|시(?![장민])|역)")
NOT_LATIN = re.compile("[\u0370-\u1fff\u3040-\u9fff\uac00-\ud7af]")


def sign_places(lines: list[TextLine], items: list[SceneItem], gazetteer,
                codes: set[str]) -> list[tuple[float, float, float, str]]:
    found = []  # spot, strength, sign text
    alone: dict[str, tuple[list, str]] = {}  # signs that are nothing but a place name
    for text in (line.text for line in lines):
        found += _spelled_out(text, gazetteer, codes) + _east_asian(text, gazetteer, codes) + _local_shop(text, gazetteer, codes)
        name = re.sub(r"^[^\w]+|[\s\d.,:→←↑↓-]*(?:\b(?:km|mi|miles)\b)?\W*$", "", text).casefold()
        if len(name) >= (2 if SCRIPT.fullmatch(name) else 4) and name not in COMMON and not _is_chain(name):
            spots = [s for s in gazetteer.named(name) if s.main or s.population >= 100_000 or NOT_LATIN.search(name)]
            if spots:
                alone[name] = spots, text
    for item in items:
        if item.kind in ("landmark", "business"):
            found += _spelled_out(item.name, gazetteer, codes) + _local_shop(item.name, gazetteer, codes)
    listed = _listed_together(alone)
    found += listed or _alone(alone, gazetteer, codes)

    best: list[tuple[float, float, float, str]] = []
    for spot, strength, text in sorted(found, key=lambda f: -f[1]):
        if not any(distance_km(spot[:2], b[:2]) < 5 for b in best):
            best.append((spot.lat, spot.lon, round(strength, 2), text))
    return best[:MAX_PLACES]


def _pick(spots, codes: set[str]):
    """The likeliest place with a name, and how clear a choice it is from 0 to 1."""
    local = [s for s in spots if s.country in codes]
    size = lambda s: s.population * (1 if s.main else .3)
    ranked = sorted(local or spots, key=size, reverse=True)
    if not ranked:
        return None, 0
    top, *others = ranked
    rival = max((size(s) for s in others if distance_km(s[:2], top[:2]) > 50), default=0)
    clear = 1 if size(top) >= 5 * rival else .5
    return top, clear * (.4 if codes and not local else 1)


def _spelled_out(text: str, gazetteer, codes: set[str]) -> list:
    """Wording that only makes sense with a place: "Austin, TX", "Welcome to Bath", "Leeds City Hall"."""
    out = []
    for name, region in ZIPPED.findall(text):
        out += _within(name, region, gazetteer, text, .9)
    parts = text.split(",")
    for name, area in zip(parts, parts[1:]):
        out += _within(name, re.split(r"[\d(]", area)[0], gazetteer, text, .75)
    if match := TOWN_CUES.search(text):
        words = re.split(r"[\s,!]+", match[1])
        for n in range(min(4, len(words)), 0, -1):
            name = " ".join(words[:n]).casefold()
            risky = name in COMMON or _is_chain(name)
            spot, clear = _pick([s for s in gazetteer.named(name)
                                 if s.population >= (50_000 if risky else 1000) and (s.main or not risky)], codes)
            if spot:
                out.append((spot, .8 * clear, text))
                break
    for cue in PLACE_CUES:
        if match := cue.search(text):
            name = match[1].casefold()
            spot, clear = _pick([s for s in gazetteer.named(name) if s.main or s.population >= 100_000], codes)
            if spot and clear == 1 and name not in COMMON and spot.population >= (5000 if codes else 200_000):
                out.append((spot, .6, text))
    return out


def _within(name: str, area: str, gazetteer, text: str, strength: float) -> list:
    """A town followed by its state, province or country."""
    area = area.strip(" .")
    regions = set(gazetteer.region_codes(area))
    if area in STATES:
        regions.add(f"US.{area}")
    if area in PROVINCES:
        regions.add(f"CA.{PROVINCES[area]}")
    country = gazetteer.country_code(area) if len(area) > 2 or area in ("UK", "US") else None
    words = name.split()
    for start in range(max(0, len(words) - 4), len(words)):  # "12 Main St Austin" ends with the town
        town = " ".join(words[start:])
        spots = [s for s in gazetteer.named(town) if s.region in regions or s.country == country]
        if spots and town.casefold() not in GENERIC:
            return [(spots[0], strength, text)]
    return []


def _east_asian(text: str, gazetteer, codes: set[str]) -> list:
    """Names followed by a city or station ending, which can sit anywhere in a line without spaces."""
    out = []
    for run in SCRIPT.findall(text):
        at = 0
        while at < len(run) - 1:
            for size in range(5, 1, -1):
                name = run[at:at + size]
                ending = ENDINGS.match(run, at + size) if len(name) == size else None
                if not ending:
                    continue
                spot, clear = _pick(gazetteer.named(name + ending[0]) or gazetteer.named(name), codes)
                if spot and (not codes or spot.country in codes):
                    station = ending[0][-1] in "駅站역"  # stations are often named after a district
                    out.append((spot, clear * (.8 if not station else .7 if codes else .3), text))
                    at = ending.end() - 1
                    break
            at += 1
    return out


def _local_shop(text: str, gazetteer, codes: set[str]) -> list:
    """Chinese shop names often start with their town. Only small towns with a name found nowhere else count:
    big cities give their names to dishes, and in Japan town names are mostly surnames."""
    run = SCRIPT.match(text)
    for size in range(4, 1, -1) if run else ():
        spots = gazetteer.named(text[:size]) if len(run[0]) > size else []
        if spots:
            only = len(spots) == 1 and spots[0].country in codes & {"TW", "CN", "HK", "MO"} and spots[0].population < 100_000
            return [(spots[0], .35, text)] if only else []
    return []


def _listed_together(alone: dict) -> list:
    """Towns close to each other, as on a direction sign."""
    best: dict[str, tuple] = {}
    numbered = any(re.search(r"\w \d{1,3}(?: ?km| ?mi)?$", text) for _, text in alone.values())
    for name, (spots, text) in alone.items():
        for spot in spots:
            partners = {}
            for other, (theirs, _) in alone.items():
                if other == name:
                    continue
                near = other not in BRANDS and [s for s in theirs if 2 < distance_km(spot[:2], s[:2]) <= NEAR_KM]
                if near:
                    partners[other] = len(theirs)
            # Two common names are bound to have namesakes near each other somewhere.
            limit = 40 if len(partners) >= 2 or numbered else 6
            if any(len(spots) * n <= limit for n in partners.values()):
                key = len(partners), spot.population
                if name not in best or key > best[name][0]:
                    best[name] = key, (spot, min(.9, .5 + .1 * len(partners)), text)
    return [entry for _, entry in best.values()]


def _alone(alone: dict, gazetteer, codes: set[str]) -> list:
    """A bare name may be a shop or an advert, so it stays a weak suggestion."""
    out = []
    for name, (spots, text) in alone.items():
        spot, clear = _pick(spots, codes)
        foreign = bool(NOT_LATIN.search(name))
        if clear < 1:
            continue
        if spot.country in codes and spot.population >= (1000 if SCRIPT.fullmatch(name) else 5000):
            strength = .25 if name.replace(" ", "_") in BRANDS else .45 if spot.population >= 100_000 else .3
        elif not codes and spot.population >= 300_000 and name.replace(" ", "_") not in BRANDS:
            strength = .35 if foreign else .2
        else:
            continue
        out.append((spot, strength, text))
    return [] if len(out) >= 3 and not codes else out  # a list of far-apart cities is an advert
