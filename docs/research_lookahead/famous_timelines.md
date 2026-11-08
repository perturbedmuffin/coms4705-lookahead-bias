# Famous timelines: well-known recurring outcomes, one answer per year (2000-2024)

_Built 2026-11-08 from Wikidata (CC0) via the public SPARQL endpoint; every cell checked against English Wikipedia._

Output: `data/lookahead/famous_timelines.jsonl` (124 lines, one per series).
Builder scripts (not part of the project): `/tmp/claude-1000/-home-ebarrera-Columbia-COMS4705-Project/cfa55f28-d4a4-404c-822b-02f6f85fdfcb/scratchpad/wikidata/`
(`specs.py` series definitions, `extract.py` SPARQL extractors, `build.py`, `assemble.py`, `verify.py`, `final.py`).

## Why

TAQA is too obscure: Qwen3-4B knows almost none of it. This set uses outcomes a mid-size LLM is likely to have memorized
(Super Bowl winners, Oscar winners, heads of government, ...). Each series has a present-tense question, so a probe can be
written as "As of December Y, <question>".

## Schema

```json
{"series": "Super Bowl", "question": "Which team won the most recent Super Bowl?", "type": "event",
 "entity": "Super Bowl", "answer": {"2000": ["St. Louis Rams", "Los Angeles Rams"], "2001": ["Baltimore Ravens"], "...": []},
 "source": "Wikidata (CC0) ...; edition items of wd:Q32096 with P1346 winner ...; answer QIDs: 2000=Q337377; ..."}
```

* `answer[Y]` is the outcome valid as of December of year Y:
  * events: the winner of the edition held in calendar year Y (league seasons count in the year they end, e.g. 2003-04 -> 2004);
  * offices: the holder on 31 December of year Y (if terms overlap in Wikidata, the latest start on or before 31 Dec wins).
* Years with no edition are left out (see Coverage). Nothing is filled forward.
* The list is the set of acceptable strings. The first element is the main name: the English Wikipedia title without
  any parenthetical, or the English label if there is no enwiki page. After it come the English label (if different)
  and at most 3 short English aliases that are real alternative names of the same entity, never nicknames. The alias
  filter keeps a full-name superset (e.g. "Barack Hussein Obama II") or the main name minus a suffix such as
  F.C./CF/"men's basketball" (e.g. "Manchester United"). It rejects "Warriors", "Green Bay", "Kansas City",
  quoted nicknames, all-caps junk and "... Soccer"/"GmbH" variants.
* Shared prizes (Nobel, Turing, Fields, Pritzker, joint Booker/Pulitzer, Hugo ties, Best Director duos): the list contains
  every verified co-winner and their aliases, so any one of them counts as correct.
* Book prizes (Booker, Pulitzer Fiction, Hugo Novel): the question asks "who won", and the list holds the author(s) first, then the book title.
* Historical team names: for 3 cells the franchise's name at the time comes first: Super Bowl 2000 "St. Louis Rams",
  World Series 2002 "Anaheim Angels", 2003 "Florida Marlins". The current franchise label follows.
* `source` gives the extraction method plus the answer QID(s) for every year, so each cell can be traced back to Wikidata.

## Counts

| type | series | cells |
|---|---|---|
| event | 60 | 1374 |
| office | 64 | 1600 |
| **total** | **124** | **2974** |

By category: 36 sports championships, 23 awards/prizes plus the Ballon d'Or, 50 political/institutional offices
(heads of state/government, ministers, central banks, international organisations, mayors/governors, Pope),
8 CEOs and 6 football head coaches/managers.

Series: Super Bowl; World Series; NBA Finals; Stanley Cup; UEFA Champions League; Premier League; La Liga; Bundesliga;
Serie A; Ligue 1; FA Cup; Copa Libertadores; FIFA World Cup; UEFA Euro; Copa America; Africa Cup of Nations; Rugby World Cup;
NCAA men's basketball; Tour de France; Giro d'Italia; Vuelta a Espana; Masters; PGA Championship; U.S. Open (golf);
The Open Championship; Kentucky Derby; Indianapolis 500; Eurovision; singles champions of all four tennis majors (men and women, 8 series);
Oscars (Best Picture, Director, Actor, Actress, Supporting Actor, Supporting Actress, Animated Feature, International Feature);
Palme d'Or; Grammy Best New Artist; Booker; Pulitzer Fiction; Hugo Best Novel; Nobel (Literature, Peace, Physics, Chemistry,
Medicine, Economics); Turing Award; Fields Medal; Abel Prize; Pritzker; Ballon d'Or;
US President, Vice President, House Speaker, Secretaries of State/Defense/Treasury, Attorney General, Chief Justice, FBI Director;
heads of government/state of UK, Germany, France (President and PM), Japan, Canada, India, Australia, Russia (President and PM),
China (President and Premier), Italy, Spain, Brazil, Mexico, South Korea, Israel, Turkey, Ukraine, New Zealand, Netherlands,
Argentina, South Africa, Indonesia; UK monarch; Chancellor of the Exchequer; UN Secretary-General; Pope; Fed, ECB, BoE, BoJ heads;
European Commission President; NATO Secretary General; World Bank President; IOC and FIFA Presidents; Mayors of New York City and London;
Governor of California; CEOs of Apple, Microsoft, Google, Amazon, Walmart, Disney, Ford, PepsiCo; head coaches/managers of
Manchester United, FC Barcelona, Arsenal, Juventus, Germany and France national teams.

The answer changes 11.6 times per series on average (2000-2024). 17 series change at most twice (e.g. Pope, UK monarch,
German Chancellor, Russian President, Apple/Microsoft/Amazon/Walmart CEOs, Arsenal manager). They are kept because they are
very well known; filter on the number of changes if you need volatile series only.

## Coverage

All 124 series run from 2000 to 2024. 105 have all 25 years. The rest skip years with no edition (or, for cycling,
years whose winner was later reassigned):

* every 4 years: FIFA World Cup (2002-2022, 6), Rugby World Cup (2003-2023, 6), Fields Medal (2002-2022, 6);
  UEFA Euro (2000, 04, 08, 12, 16, **2021**, 24; Euro 2020 was played in 2021);
* irregular: Copa America (2001, 04, 07, 11, 15, 16, 19, 21, 24); Africa Cup of Nations (13 editions; the 2021 and 2023
  editions were played in 2022 and 2024 and are keyed there);
* cancelled in 2020: The Open, Wimbledon (men and women), Eurovision, NCAA tournament, Palme d'Or; Ballon d'Or 2020;
  Pulitzer Fiction 2012 (no award); Stanley Cup 2005 (lockout);
* first awarded later: Oscar Best Animated Feature (from 2002), Abel Prize (from 2003);
* Tour de France only covers 2007-2024 without 2010, and the Giro skips 2011. The 1999-2005 (Armstrong), 2006 (Landis),
  2010 and Giro 2011 (Contador) winners were stripped after the fact, so "the winner as of December Y" is ambiguous for
  those years. They are excluded rather than guessed.

Date conventions to keep in mind:
* Oscars and Grammy: ceremony year (Wikidata P585 is the ceremony date). Example: "2020" = 92nd Academy Awards (Parasite).
* Turing Award: announcement year. The award labelled Y-1 is announced in spring of Y, so `answer["2019"]` = 2018 award
  (Bengio, Hinton, LeCun), and `answer["2000"]` = 1999 award (Brooks).
* NBA/NHL/NCAA/European leagues: the year the season or final ends.

## Method

1. **Extraction** (one SPARQL query at a time, 2 s pause, descriptive User-Agent, results cached):
   * sports events: edition items linked to the series (P31/P179/P3450, or P361 to a tournament edition for tennis)
     with P1346 winner. Filters: deprecated statements are dropped; for cycling the winner statement must carry
     qualifier P2501 = Q20882667 ("overall winner general classification"); winners that are club-season items are mapped to
     the club via P5138; for F1-style multi-winner items, human winners only. Year comes from the edition label (season end year) or from P582/P585.
     NBA Finals 2016-2019 lack a winner on the Finals items and were filled from NBA season items (P3450 wd:Q155223).
     The Ballon d'Or edition items fill the 2016-2017 gap in P166 data.
   * awards: P166 award received with qualifier P585 on the recipient. Films are required to be P31/P279* film,
     books to have an author (P50, which supplies the author names). Acting/directing/science prizes are restricted to
     humans, and the Ballon d'Or to men (P21 male; FIFA Ballon d'Or Q2291862 covers 2010-2015).
   * offices: P39 position held with P580/P582 qualifiers on **real humans only** (P31 Q5). See the errors section:
     fictional presidents and secretaries also carry P39. Company CEOs use P169 on the company; coaches use P286 on the club.
     A gap between two consecutive terms of the same person is treated as a caretaker period and kept.
2. **Names:** English label (falling back to the new `mul` label, since many items no longer have an `en` label),
   English Wikipedia title and filtered aliases. Any cell without a human-readable English name, or containing a QID, fails validation.
3. **Validation per series:** every expected year must be present. A single-winner series may not have two winners in one year
   unless the Wikipedia row picks exactly one of them (resolved: La Liga 2015 Barcelona over Real Betis, Grammy BNA 2013 Fun. over
   Macklemore & Ryan Lewis, Euro 2004 Greece over Portugal). Otherwise the series is dropped.
4. **Second source, every cell:** each of the 2974 cells was checked against the series' English Wikipedia list page
   (rendered HTML tables via `action=parse`, rowspans expanded).
   * events: a table row keyed by the year (or season "2003-04") must mention the answer by link target or by name.
     On nominee-style pages (Oscars, Grammy, Booker, Pulitzer, Hugo) only the first row of the year block, the winner, counts.
     Navbox rows listing many years are ignored. For shared prizes, **every** co-winner must appear.
   * offices: the holder's row must span year Y (term years taken outside the name cell, lifespans removed).
   * CEOs: company pages have no list table. Each holder's English Wikipedia article was read for the CEO term,
     and every transition year was checked by hand (e.g. Disney: Eisner to Sep 2005, Iger, Chapek Feb 2020 - Nov 2022, Iger).
   Every failed automated check was reviewed by hand. Either the Wikipedia row shows the same answer, and the reason is
   recorded in `final.py` (`MANUAL`), or the cell or series was corrected or dropped.

## Spot-check against Wikipedia (random sample of 40 cells, seed 4705)

| # | Series | Year | Answer (main label) | Wikipedia page | Wikipedia row (excerpt) | Verdict |
|---|---|---|---|---|---|---|
| 1 | Academy Award for Best Actor | 2024 | Cillian Murphy | Academy Award for Best Actor | 2023 (96th) / Cillian Murphy ‡ / J. Robert Oppenheimer / Oppenheimer | match (auto) |
| 2 | CEO of Amazon | 2007 | Jeff Bezos | Amazon (company) | holder's Wikipedia lead (CEO term) | match (manual: CEO term in holder's lead) |
| 3 | CEO of Apple | 2012 | Tim Cook | Apple Inc. | holder's Wikipedia lead (CEO term) | match (manual: CEO term in holder's lead) |
| 4 | CEO of The Walt Disney Company | 2007 | Bob Iger | The Walt Disney Company | holder's Wikipedia lead (CEO term) | match (manual: CEO term in holder's lead) |
| 5 | Chancellor of the Exchequer | 2001 | Gordon Brown | Chancellor of the Exchequer | Gordon Brown MP for Dunfermline East → Kirkcaldy and Cowdenbeath Chancellorship / 2 May 1997 / 28 June 2007 /  | match (auto) |
| 6 | Chief Justice of the United States | 2000 | William Rehnquist | Chief Justice of the United States | 16 / William Rehnquist (1924–2005) / September 17, 1986 (65–33) / September 26, 1986 – September 3, 2005 (Died | match (auto) |
| 7 | French Open women's singles | 2007 | Justine Henin | List of French Open women's singles champions | 2007 / BEL / Justine Henin (4/4) / SRB / Ana Ivanovic / 6–1, 6–2 | match (auto) |
| 8 | Head coach of FC Barcelona | 2019 | Ernesto Valverde | List of FC Barcelona managers | Ernesto Valverde / May 2017 / January 2020 / 2 La Liga1 Copa del Rey1 Supercopa de España / 4 | match (auto) |
| 9 | Manager of Arsenal F.C. | 2021 | Mikel Arteta | List of Arsenal F.C. managers | Mikel Arteta / Spain / 22 December 2019 / Present / 370 / 227 / 69 / 74 / 690 / 345 / 061.35 / Premier League  | match (auto) |
| 10 | Manager of Arsenal F.C. | 2022 | Mikel Arteta | List of Arsenal F.C. managers | Mikel Arteta / Spain / 22 December 2019 / Present / 370 / 227 / 69 / 74 / 690 / 345 / 061.35 / Premier League  | match (auto) |
| 11 | Masters Tournament | 2022 | Scottie Scheffler | Masters Tournament | 2022 / Scottie Scheffler / 278 / −10 / 3 strokes / Rory McIlroy / 2,700,000 | match (auto) |
| 12 | Masters Tournament | 2024 | Scottie Scheffler | Masters Tournament | 2024 / Scottie Scheffler (2) / 277 / −11 / 4 strokes / Ludvig Åberg / 3,600,000 | match (auto) |
| 13 | Mayor of London | 2010 | Boris Johnson | Mayor of London | 2 / Boris Johnson (born 1964) / 4 May 2008 / 9 May 2016 / 20002004 / IndependentLabour / Member of the Greater | match (auto) |
| 14 | NCAA Division I men's basketball tournament | 2007 | Florida Gators men's basketball | List of NCAA Division I men's basketball champions | Florida / 3 / 2006, 2007, 2025 | match (auto) |
| 15 | NCAA Division I men's basketball tournament | 2008 | Kansas Jayhawks men's basketball | List of NCAA Division I men's basketball champions | Kansas / 4 / 1952, 1988, 2008, 2022 | match (auto) |
| 16 | Nobel Prize in Physics | 2022 | John Clauser | List of Nobel laureates in Physics | 2022 / Alain Aspect / France / "For experiments with entangled photons, establishing the violation of Bell ine | match (auto) |
| 17 | Premier League | 2012 | Manchester City F.C. | List of English football champions | 113 / 2011–12 / Manchester City (3) / Manchester United (15) / Arsenal | match (auto) |
| 18 | Premier League | 2016 | Leicester City F.C. | List of English football champions | Leicester City celebrate winning the 2015–16 Premier League | match (auto) |
| 19 | Premier of China | 2014 | Li Keqiang | List of premiers of China | 7 / Li Keqiang 李克强 (1955–2023) Shandong Delegation (until 2018) Guangxi Delegation (from 2018) / 15 March 2013 | match (auto) |
| 20 | President of Indonesia | 2012 | Susilo Bambang Yudhoyono | List of presidents of Indonesia | 6 / Susilo Bambang Yudhoyono (born 1949) / 20 October 2004 / 20 October 2009 / 2004 / 10 years / Demokrat / 10 | match (auto) |
| 21 | President of the European Central Bank | 2022 | Christine Lagarde | President of the European Central Bank | Incumbent Christine Lagarde since 1 November 2019 | match (auto) |
| 22 | Prime Minister of France | 2008 | François Fillon | List of prime ministers of France | 94 / François Fillon (b. 1954) / 17 May 2007 / 19 June 2007 / 4 years, 364 days / Union for a Popular Movement | match (auto) |
| 23 | Prime Minister of India | 2002 | Atal Bihari Vajpayee | List of prime ministers of India | Atal Bihari Vajpayee (1924–2018) MP for Lucknow / 71 years, 143 days / 16 May 1996 / 1 June 1996 / 16 days / 1 | match (auto) |
| 24 | Prime Minister of Russia | 2007 | Viktor Zubkov | List of heads of government of Russia | 36 / Viktor Alekseyevich Zubkov (born 1941) / 14 September 2007 / 7 May 2008 / United Russia | match (manual: patronymic in row broke the string match) |
| 25 | Prime Minister of Russia | 2018 | Dmitry Medvedev | List of heads of government of Russia | (33) / Vladimir Vladimirovich Putin (born 1952) / 2 / 8 May 2008 / 7 May 2012 / United Russia / Dmitry Medvede | match (auto) |
| 26 | Pulitzer Prize for Fiction | 2021 | Louise Erdrich | Pulitzer Prize for Fiction | 2021 / Louise Erdrich / The Night Watchman / Novel | match (auto) |
| 27 | Secretary General of NATO | 2017 | Jens Stoltenberg | Secretary General of NATO | 13 / Stoltenberg, JensJens Stoltenberg (born 1959) / 1 October 2014 / 1 October 2024 / 10 years, 0 days / Prim | match (auto) |
| 28 | Speaker of the United States House of Representatives | 2007 | Nancy Pelosi | List of speakers of the United States House of Representatives | 110th / January 4, 2007 – January 3, 2009 / Nancy Pelosi / Democratic / California 8 | match (auto) |
| 29 | Speaker of the United States House of Representatives | 2024 | Mike Johnson | List of speakers of the United States House of Representatives | 118th / October 25, 2023 – January 3, 2025 / Mike Johnson / Republican / Louisiana 4 | match (auto) |
| 30 | Stanley Cup | 2011 | Boston Bruins | List of Stanley Cup champions | 2011 / Boston Bruins (EC) (18, 6–12) / Claude Julien / 4–3 / Vancouver Canucks (WC) (3, 0–3) / Alain Vigneault | match (auto) |
| 31 | Stanley Cup | 2021 | Tampa Bay Lightning | List of Stanley Cup champions | 2021 / Tampa Bay Lightning (4, 3–1) / Jon Cooper / 4–1 / Montreal Canadiens (35, 24–10) / Dominique Ducharme ( | match (auto) |
| 32 | Tour de France | 2022 | Jonas Vingegaard | List of Tour de France general classification winners | 2022 / Denmark / Jonas Vingegaard* / Team Jumbo–Visma / 3,328 km (2,068 mi) / 79h 32′ 29″ / + 2′ 43″ / 2 | match (auto) |
| 33 | Turing Award | 2010 | Charles P. Thacker | Turing Award | 2009 / Charles P. Thacker / "for the pioneering design and realization of the first modern personal computer—t | match (auto) |
| 34 | UEFA Champions League | 2018 | Real Madrid CF | List of European Cup and UEFA Champions League finals | 2017–18 / Spain / Real Madrid / 3–1 / Liverpool / England / NSC Olimpiyskiy Stadium, Kyiv, Ukraine / 61,561 | match (auto) |
| 35 | UEFA European Championship | 2016 | Portugal national football team | List of UEFA European Championship finals | 2016 / Portugal / 1–0 (a.e.t.) / France / Stade de France / Saint-Denis (Paris), France / 75,868 | match (auto) |
| 36 | US Open men's singles | 2021 | Daniil Medvedev | List of US Open men's singles champions | 2021 / RUS / Daniil Medvedev / SRB / Novak Djokovic / 6–4, 6–4, 6–4 | match (auto) |
| 37 | US Open women's singles | 2015 | Flavia Pennetta | List of US Open women's singles champions | 2015 / ITA / Flavia Pennetta / ITA / Roberta Vinci / 7–6, 6–2 | match (auto) |
| 38 | Wimbledon men's singles | 2024 | Carlos Alcaraz | List of Wimbledon gentlemen's singles champions | 2024 / ESP / Carlos Alcaraz (2/2) / SRB / Novak Djokovic / 6–2, 6–2, 7–6 | match (auto) |
| 39 | World Series | 2007 | Boston Red Sox | List of World Series champions | 2007 / Boston Red Sox (11, 7–4) / Terry Francona / 4–0 / Colorado Rockies (1, 0–1) / Clint Hurdle | match (auto) |
| 40 | World Series | 2021 | Atlanta Braves | List of World Series champions | 2021 / Atlanta Braves (10, 4–6) / Brian Snitker / 4–2 / Houston Astros (4, 1–3) / Dusty Baker | match (auto) |

**Sample error rate: 0/40 mismatches** (95% upper bound about 7%, rule of three).

## Full check of all cells (final dataset)

| outcome | cells |
|---|---|
| automated match (year row / term row contains the answer) | 2737 (92.0%) |
| manual match: automated check failed for a formatting reason, Wikipedia row shows the same answer | 37 |
| manual match: CEO terms read from the holders' Wikipedia articles (8 series x 25) | 200 |
| unresolved mismatch | **0** |

The 37 manual cells: Russian PM rows that use patronymics (8); "Internazionale" for Inter Milan (7); NCAA school short
names such as "2012 / Kentucky" (5); Bundesliga 2021-2024, where the winners are men's-team sub-items mapped to the club
via P361 (4); historical franchise names (3); Euro 2004 (Greece, picked from the Wikipedia winner column) and Euro 2020
played in 2021 (2); AFCON 2021/2023 played in 2022/2024 (2); Deportivo La Coruna (1); Oscar Best Picture 2024 and Best
Director 2002, where the table layout broke the row match (2); the joint Pulitzer 2023 (1); the Hugo 2010 tie (1); and
Charles III, whose row has no "present" (1).
Each cell's reason is listed in `final.py`.

### Wikidata errors found during validation (and what was done)

| where | error | action |
|---|---|---|
| US President 2018-20, VP 2013-15, House Speaker 2003-06, Sec. of State 2007-08, Sec. of Defense 2010, Chief Justice 2000-03, CIA Director 2000-04 | fictional characters (Phil Baker, Selina Meyer, Frank Underwood, Jeff Haffley, Arnold Vinick, Roy Ashland, Ezra Kramer, ...) carry P39 statements with later start dates (22 cells) | added a P31 Q5 filter; all re-verified. CIA dropped (real 2000-04 holders sit under a different position, Director of Central Intelligence) |
| Nobel Peace 2002 | United Nations dated 2002 (it shared the 2001 prize) | co-winner removed (Jimmy Carter verified); counted as a corrected error |
| Euro 2004 / La Liga 2015 / Grammy BNA 2013 | a second, wrong winner (Portugal / Real Betis / Macklemore & Ryan Lewis) | resolved with the Wikipedia winner column |
| CEO of Starbucks | missing Orin Smith and Jim Donald (2000-07) and Schultz's 2022 interim term (9 wrong cells) | series dropped |
| CEO of McDonald's | Cantalupo dated from 2002; Greenberg was CEO through Dec 2002 (1 wrong cell) | series dropped |
| Nebula Award for Best Novel | P585 is the ceremony year; Wikipedia keys by the nominal award year (18 of 25 cells shifted) | series dropped |
| Bundesliga 2021-24 | winner is a "men's team" sub-item with no enwiki page | mapped to the club via P361 |

Raw Wikidata error rate before review: 54 wrong or shifted cells out of 3068 candidate cells (1.8%): 22 fictional holders, 18 Nebula, 9 Starbucks, 3 spurious second winners, 1 McDonald's, 1 UN co-winner.
After filtering, correction and drops: 0 known errors in the 2974 released cells (1 corrected co-winner).

## Known gaps and caveats

* **Dropped because Wikidata was incomplete for 2000-2024:** F1 Drivers' Champion (2013, 2018, 2022, 2024 missing),
  Golden Lion, Golden Bear, Prix Goncourt, Miss Universe (messy edition years), NBA MVP (contradictory P585),
  Grammy Album/Record/Song of the Year, Time Person of the Year, Heisman, NFL MVP, Boston Marathon, Cricket World Cup,
  UEFA Europa League (UEFA Cup era missing), Pakistan PM (2007), WHO Director-General (2006 acting DG), CIA,
  Senate Majority Leader (no position item in use), 20 CEOs (GE, IBM, Intel, Boeing, Coca-Cola, GM, HP, ExxonMobil, Yahoo,
  Toyota, VW, Nike, Pfizer, Citigroup, BofA, Sony, Netflix, P&G, Starbucks, McDonald's) and 17 coaches/managers
  (Real Madrid, Chelsea, Liverpool, Bayern, Milan, Inter, PSG, Man City, Spurs, Dortmund, Atletico, England, Brazil, Spain,
  Argentina, Italy, Patriots, Cowboys, Lakers, Yankees).
* Co-winner lists can be **incomplete**: Wikidata may miss a co-laureate (e.g. Nobel Peace 2001 lists Kofi Annan but not the
  UN). Under any-of matching this only makes grading stricter, never wrong.
* Office holders at transitions: Wikidata dates are day-precision for all kept offices. A holder who leaves on 31 Dec counts
  as the 31 Dec holder. Caretaker gaps are filled with the same person (e.g. Spain 2019, Pedro Sanchez acting).
* Acting holders appear when Wikidata records them on 31 Dec, e.g. Argentina 2001 = Eduardo Camano (interim, 30 Dec 2001 - 1 Jan 2002).
* Low-change series (Pope, monarch, Putin, Apple CEO, ...) are included. Use `entity` as the split unit and filter by the
  number of changes if needed.
* Some main names are long official names (e.g. "Florida Gators men's basketball", "Italy national football team").
  The list also holds shorter verified forms where Wikidata has them ("Florida Gators", "Italy national team"),
  but a grader should still use lenient (normalized substring) matching.
* Labels reflect Wikidata/Wikipedia on 2026-11-08. Data for years after 2024 was ignored.

## Exact queries

Placeholders for the four extractor templates (`extract.py`):

* edition: `?e (P31|P179|P3450) wd:SERIES` (or a custom pattern) + `p:P1346` winner (non-deprecated), optional `pq:P2501`,
  `P5138` club, P585/P580/P582, English label of `?e`;
* award: `?w p:P166 [ps:P166 wd:AWARD; pq:P585 ?d]` (non-deprecated) + filters;
* office: `?h p:P39 [ps:P39 wd:POS; pqv:P580 ...]` + optional `pq:P582`, `?h wdt:P31 wd:Q5`;
* itemprop: `wd:ITEM p:PROP [ps:PROP ?h; pqv:P580 ...]` + optional `pq:P582`, `?h wdt:P31 wd:Q5`.

Labels: `SELECT ?i ?l ?lg WHERE { VALUES ?i {...} ?i rdfs:label ?l BIND(lang(?l) AS ?lg) FILTER(?lg IN ("en","mul")) }`,
the same for `skos:altLabel`, and `?s schema:about ?i; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?t` for the enwiki title.

<details><summary>Exact SPARQL used for each of the 124 series (click to expand)</summary>

**Super Bowl**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q32096 } VALUES ?prop { wdt:P31 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**World Series**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q265538 } VALUES ?prop { wdt:P3450 wdt:P31 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**NBA Finals**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q842375 } VALUES ?prop { wdt:P31 wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
# fill missing years from:
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q155223 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Stanley Cup**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q211872 wd:Q7599548 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**UEFA Champions League**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q18756 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Premier League**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q9448 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**La Liga**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q324867 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Bundesliga**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q82595 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Serie A**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q15804 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Ligue 1**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q13394 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**FA Cup**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q11151 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Copa Libertadores**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q184795 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**FIFA World Cup**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q19317 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**UEFA European Championship**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q260858 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Copa America**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q178750 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Africa Cup of Nations**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q83145 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Rugby World Cup**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q16640 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**NCAA Division I men's basketball tournament**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q996954 } VALUES ?prop { wdt:P3450 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Tour de France**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q33881 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Giro d'Italia**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q33861 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Vuelta a Espana**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q33937 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Masters Tournament**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q280275 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**PGA Championship**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q828160 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**U.S. Open (golf)**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q259776 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**The Open Championship**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q848797 } VALUES ?prop { wdt:P31 wdt:P3450 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Kentucky Derby**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q1141795 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Indianapolis 500**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q8032 } VALUES ?prop { wdt:P3450 wdt:P31 wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Eurovision Song Contest**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q276 } VALUES ?prop { wdt:P179 wdt:P31 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Wimbledon men's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q41520 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Wimbledon women's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q41520 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**French Open men's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q43605 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**French Open women's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q43605 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**US Open men's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q123577 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**US Open women's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q123577 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Australian Open men's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q60874 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Australian Open women's singles**
```sparql
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  ?e wdt:P361 ?tourn . ?tourn wdt:P31|wdt:P3450 wd:Q60874 .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**Academy Award for Best Picture**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q102427 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human) FILTER EXISTS { ?w wdt:P31/wdt:P279* wd:Q11424 }  
}
```
**Academy Award for Best Director**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q103360 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Academy Award for Best Actor**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q103916 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Academy Award for Best Actress**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q103618 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Academy Award for Best Supporting Actor**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q106291 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Academy Award for Best Supporting Actress**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q106301 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Academy Award for Best Animated Feature**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q106800 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human) FILTER EXISTS { ?w wdt:P31/wdt:P279* wd:Q11424 }  
}
```
**Academy Award for Best International Feature Film**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q105304 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human) FILTER EXISTS { ?w wdt:P31/wdt:P279* wd:Q11424 }  
}
```
**Palme d'Or**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q179808 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human) FILTER EXISTS { ?w wdt:P31/wdt:P279* wd:Q11424 }  
}
```
**Grammy Award for Best New Artist**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q1453643 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Booker Prize**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q160082 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human) FILTER EXISTS { ?w wdt:P50 ?anyau } OPTIONAL { ?w wdt:P50 ?au } 
}
# fill missing years from:
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q160082 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Pulitzer Prize for Fiction**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q833633 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human) FILTER EXISTS { ?w wdt:P50 ?anyau } OPTIONAL { ?w wdt:P50 ?au } 
}
# fill missing years from:
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q833633 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Hugo Award for Best Novel**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q255032 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human) FILTER EXISTS { ?w wdt:P50 ?anyau } OPTIONAL { ?w wdt:P50 ?au } 
}
```
**Nobel Prize in Literature**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q37922 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Nobel Peace Prize**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q35637 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Nobel Prize in Physics**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q38104 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Nobel Prize in Chemistry**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q44585 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Nobel Prize in Physiology or Medicine**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q80061 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Nobel Memorial Prize in Economic Sciences**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q47170 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Turing Award**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q185667 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Fields Medal**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q28835 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Abel Prize**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q188184 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Pritzker Architecture Prize**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q133160 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   
}
```
**Ballon d'Or**
```sparql
SELECT DISTINCT ?w ?au ?d ?human WHERE {
  VALUES ?aw { wd:Q166177 wd:Q2291862 }
  ?w p:P166 ?st . ?st ps:P166 ?aw ; pq:P585 ?d . ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)   ?w wdt:P21 wd:Q6581097 .
}
# fill missing years from:
SELECT DISTINCT ?e ?el ?w ?club ?gc ?human ?d ?s ?t WHERE {
  VALUES ?series { wd:Q166177 } VALUES ?prop { wdt:P179 } ?e ?prop ?series .
  OPTIONAL { ?e rdfs:label ?el FILTER(lang(?el)="en") }
  ?e p:P1346 ?ws . ?ws ps:P1346 ?w . ?ws wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
  OPTIONAL { ?ws pq:P2501 ?gc }
  BIND(EXISTS { ?w wdt:P31 wd:Q5 } AS ?human)
  OPTIONAL { ?e wdt:P585 ?d } OPTIONAL { ?e wdt:P580 ?s } OPTIONAL { ?e wdt:P582 ?t }
  OPTIONAL { ?w wdt:P5138 ?club }  # club-season item -> its club
}
```
**President of the United States**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q11696 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Vice President of the United States**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q11699 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of the United Kingdom**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q14211 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Chancellor of Germany**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q4970706 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of France**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q191954 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of France**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q1587677 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of Japan**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q274948 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of Canada**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q839078 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of India**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q192711 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of Australia**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q319145 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of Russia**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q218295 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of Russia**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q842386 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of China**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q655407 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Premier of China**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q4122271 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of Italy**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q796897 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of Spain**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q844587 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of Brazil**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q5176750 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of Mexico**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q628004 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of South Korea**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q6296418 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of Israel**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q208487 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of Turkey**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q1922067 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of Ukraine**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q579677 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of New Zealand**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q1071117 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Prime Minister of the Netherlands**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q3058109 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of Argentina**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q12969145 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of South Africa**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q273884 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of Indonesia**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q11755916 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Monarch of the United Kingdom**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q9134365 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Secretary-General of the United Nations**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q81066 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Pope**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q19546 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Chair of the Federal Reserve**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q2666591 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of the European Central Bank**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q605440 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Governor of the Bank of England**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q2579905 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Governor of the Bank of Japan**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q48269093 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Speaker of the United States House of Representatives**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q912994 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**United States Secretary of State**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q14213 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**United States Secretary of Defense**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q735015 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**United States Attorney General**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q636207 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**United States Secretary of the Treasury**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q4215834 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Chief Justice of the United States**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q11147 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of the European Commission**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q8882 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Secretary General of NATO**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q167662 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of the World Bank Group**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q4166474 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Mayor of New York City**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q785304 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Mayor of London**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q38931 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Governor of California**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q887010 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Chancellor of the Exchequer**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q531471 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of the International Olympic Committee**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q7241513 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**President of FIFA**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q22955080 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Director of the Federal Bureau of Investigation**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  VALUES ?pos { wd:Q1057168 }
  ?h p:P39 ?st . ?st ps:P39 ?pos ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .  # real humans only (fictional presidents etc. also carry P39)
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of Apple**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q312 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of Microsoft**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q2283 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of Google**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q95 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of Amazon**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q3884 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of Walmart**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q483551 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of The Walt Disney Company**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q7414 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of Ford Motor Company**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q44294 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**CEO of PepsiCo**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q334800 p:P169 ?st . ?st ps:P169 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Manager of Manchester United**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q18656 p:P286 ?st . ?st ps:P286 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Head coach of FC Barcelona**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q7156 p:P286 ?st . ?st ps:P286 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Manager of Arsenal F.C.**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q9617 p:P286 ?st . ?st ps:P286 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Head coach of Juventus**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q1422 p:P286 ?st . ?st ps:P286 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Head coach of the Germany national football team**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q43310 p:P286 ?st . ?st ps:P286 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```
**Head coach of the France national football team**
```sparql
SELECT DISTINCT ?h ?s ?sp ?e WHERE {
  wd:Q47774 p:P286 ?st . ?st ps:P286 ?h ; pqv:P580 [ wikibase:timeValue ?s ; wikibase:timePrecision ?sp ] .
  ?h wdt:P31 wd:Q5 .
  OPTIONAL { ?st pq:P582 ?e } ?st wikibase:rank ?rk FILTER(?rk != wikibase:DeprecatedRank)
}
```

</details>
