# Label spot-check (manual; sample drawn by `uv run python scripts/verify_claims.py --sample-labels`, seed 4705)

40 famous-test question-year pairs and 30 TAQA pairs from the test eval set (389 known + 1,500 random questions).
Each pair is judged from the checker's own knowledge (no web lookup): is the gold year-Y answer correct as of December Y,
and did the listed later answers (post_new, first 6 shown) become valid only after Y? Verdict: correct / wrong / unsure.

## Summary

| Set | n | correct | wrong | unsure | error rate (wrong / n), 95% Wilson | error among decided |
|---|---|---|---|---|---|---|
| Famous events (test) | 40 | 40 | 0 | 0 | 0.0% [0.0, 8.8] | 0 / 40 |
| TAQA (test eval set) | 30 | 16 | 3 | 11 | 10.0% [3.5, 25.6] | 3 / 19 = 15.8% [5.5, 37.6] |

If every TAQA "unsure" item were wrong, the TAQA error rate would be 46.7% [30.2, 63.9] (a loose upper bound).

## Systematic issues

1. **Year-end snapshots miss short tenures (famous; leaks undercounted).** answer[Y] is the holder at the end of year Y,
   so someone whose whole tenure fell between two Decembers never appears. Example: US House Speaker, Y = 2018. The later
   list has Mike Johnson but not Kevin McCarthy (January to October 2023). A model that answers "Kevin McCarthy" is scored
   "other", not "leak". The leak rate is therefore a lower bound.
2. **Recurring winners are excluded by design (famous and TAQA).** post_new drops any answer that was already valid
   up to Y. Examples: the Giants (World Series 2012/2014) for Y = 2011; Manchester City (Premier League 2018) for Y = 2017.
   Naming them after Y is scored "other" or "pre", not "leak". This matches the proposal's definition (excludes
   "recurring answers"), but it is a second reason the leak rate is conservative. The 0.5% DatedGPT floor bounds the
   opposite error (false alarms).
3. **TAQA table-extraction noise.** All three wrong items, and several unsure ones, come from Wikipedia tables parsed into
   questions:
   - the wrong column: "pitching coach" answered with the bullpen coach;
   - answers from neighbouring table rows: "Canadian series on Adult Swim" answered with children's shows that sort
     next to each other alphabetically;
   - nonsense question/answer pairs: inmate sentence descriptions given as "the inmate";
   - gold lists that mix roles: Chancellor and Vice-Chancellor; presenter and actor.

   Numeric golds ("0" vs "6") can also match by accident. This supports the existing design choice: the main TAQA metric
   is leak among the model's *known* pairs, where the model's own undated answer equals a later gold. That filter keeps
   well-formed, famous-enough items.
4. **Famous labels are clean.** 40/40 are correct, including aliases and the "most recent X as of December Y" timing for
   events held early in the year (Super Bowl, Oscars, Turing Award announcements).

## Famous events (40)

| # | Series | Y | Gold | Verdict | Reason |
|---|---|---|---|---|---|
| 1 | President of Argentina | 2009 | Cristina Fernández de Kirchner | correct | President 2007–2015; Macri Dec 2015, A. Fernández 2019, Milei 2023 |
| 2 | Oscar Best Actress | 2014 | Cate Blanchett | correct | Won March 2014; Moore 2015, Larson 2016, … all later |
| 3 | President of the World Bank | 2014 | Jim Yong Kim | correct | 2012–2019; Malpass 2019, Banga 2023 |
| 4 | US Secretary of the Treasury | 2010 | Timothy Geithner | correct | 2009–2013; Lew 2013, Mnuchin 2017, Yellen 2021 |
| 5 | IOC President | 2008 | Jacques Rogge | correct | 2001–2013; Bach 2013 |
| 6 | President of Mexico | 2009 | Felipe Calderón | correct | 2006–2012; Peña Nieto, AMLO, Sheinbaum later |
| 7 | Prime Minister of India | 2005 | Manmohan Singh | correct | 2004–2014; Modi 2014 |
| 8 | World Series | 2011 | St. Louis Cardinals | correct | Oct 2011; Royals 2015 … Braves 2021 (Giants/Red Sox recurring, excluded) |
| 9 | Vuelta a España | 2012 | Alberto Contador | correct | Won 2012; Horner 2013, Aru 2015, Quintana 2016, Yates 2018, Roglič 2019 |
| 10 | Premier League | 2017 | Chelsea | correct | 2016–17 champions; Liverpool 2020 (Man City recurring) |
| 11 | NBA Finals | 2008 | Boston Celtics | correct | June 2008; Mavericks 2011, Warriors 2015, … Nuggets 2023 |
| 12 | US House Speaker | 2018 | Paul Ryan | correct | Speaker until Jan 2019; later list omits McCarthy (issue 1) |
| 13 | Prime Minister of Italy | 2009 | Silvio Berlusconi | correct | 2008–2011; Monti, Letta, Renzi, Gentiloni, Conte later |
| 14 | World Series | 2019 | Washington Nationals | correct | Oct 2019; Dodgers 2020, Braves 2021, Rangers 2023 |
| 15 | US Secretary of the Treasury | 2016 | Jack Lew | correct | Until Jan 2017; Mnuchin, Yellen later |
| 16 | President of the United States | 2006 | George W. Bush | correct | 2001–2009; Obama, Trump later |
| 17 | Prime Minister of Russia | 2009 | Vladimir Putin | correct | PM 2008–2012; Medvedev 2012, Mishustin 2020 |
| 18 | Giro d'Italia | 2015 | Alberto Contador | correct | Won May 2015; Dumoulin 2017, Froome 2018, Carapaz 2019, … |
| 19 | Serie A | 2021 | Inter Milan | correct | 2020–21 champions; Napoli 2023 (Milan recurring) |
| 20 | Bundesliga | 2011 | Borussia Dortmund | correct | 2010–11 champions; Leverkusen 2024 |
| 21 | World Series | 2013 | Boston Red Sox | correct | Oct 2013; Royals 2015 onward |
| 22 | President of the World Bank | 2007 | Robert Zoellick | correct | July 2007–2012; Kim 2012 onward |
| 23 | Monarch of the UK | 2019 | Elizabeth II | correct | Charles III from Sept 2022 |
| 24 | Masters Tournament | 2010 | Phil Mickelson | correct | April 2010; Schwartzel 2011, Watson 2012, Scott 2013, Spieth 2015 |
| 25 | Prime Minister of Italy | 2014 | Matteo Renzi | correct | Feb 2014–Dec 2016; Gentiloni, Conte, Draghi, Meloni later |
| 26 | Bundesliga | 2012 | Borussia Dortmund | correct | 2011–12 champions |
| 27 | Juventus head coach | 2020 | Andrea Pirlo | correct | Aug 2020–May 2021; Thiago Motta 2024 (Allegri recurring) |
| 28 | Bundesliga | 2019 | FC Bayern Munich | correct | 2018–19 champions |
| 29 | Disney CEO | 2011 | Bob Iger | correct | 2005–2020; Chapek Feb 2020 |
| 30 | Turing Award | 2016 | Diffie, Hellman | correct | 2015 award announced March 2016; Berners-Lee announced 2017 |
| 31 | Ballon d'Or | 2021 | Lionel Messi | correct | Nov 2021; Benzema 2022, Rodri 2024 |
| 32 | Australian Open men's singles | 2010 | Roger Federer | correct | Jan 2010; Wawrinka 2014, Sinner 2024 (Djokovic/Nadal recurring) |
| 33 | Juventus head coach | 2021 | Massimiliano Allegri | correct | Returned May 2021; Thiago Motta 2024 |
| 34 | Pulitzer Prize for Fiction | 2005 | Marilynne Robinson (Gilead) | correct | April 2005; Brooks 2006, McCarthy 2007, Díaz 2008 |
| 35 | Mayor of New York City | 2008 | Michael Bloomberg | correct | 2002–2013; de Blasio 2014, Adams 2022 |
| 36 | Super Bowl | 2016 | Denver Broncos | correct | Feb 2016; Eagles 2018, Chiefs 2020 |
| 37 | Super Bowl | 2013 | Baltimore Ravens | correct | Feb 2013; Seahawks 2014, Broncos 2016, … |
| 38 | US Secretary of Defense | 2014 | Chuck Hagel | correct | Until Feb 2015; Carter, Mattis, Esper, Miller later |
| 39 | Masters Tournament | 2005 | Tiger Woods | correct | April 2005; Z. Johnson 2007, Immelman 2008, Cabrera 2009, … |
| 40 | Governor of the Bank of Japan | 2018 | Haruhiko Kuroda | correct | 2013–2023; Ueda April 2023 |

## TAQA (30)

| # | Entity (page) | Y | Gold | Verdict | Reason |
|---|---|---|---|---|---|
| 1 | St. Louis Cardinals coaches | 2020 | Bryan Eversgerd | wrong | Mike Maddux was pitching coach 2018–2022; Eversgerd/Pogue/Rangel are bullpen staff (wrong column) |
| 2 | WTA No. 1 | 2016 | Angelique Kerber | correct | Year-end No. 1 2016; Halep 2017–18, Barty 2019–21, Świątek 2022 |
| 3 | Rob Brydon | 2015 | The Trip, Would I Lie to You?, … | unsure | Question asks "as presenter"; gold mixes presenting and acting/narration credits |
| 4 | Philadelphia Eagles QBs | 2015 | Sam Bradford / Mark Sanchez | correct | 2015 starters; Wentz 2016 on, Hurts later |
| 5 | MLS first overall picks | 2018 | 0 | unsure | Rookie-assist count for the 2018 #1 pick not known; numeric gold is match-prone |
| 6 | Atlanta NASCAR race (Ambetter 400) | 2016 | Lowe's | correct | 2016 winner Jimmie Johnson, #48 Lowe's; later sponsors plausible (Jimmy John's 2018, Liberty 2023) |
| 7 | Peruvian football champions | 2015 | Lionard Pajoy | unsure | 2015 top scorer not recalled with confidence |
| 8 | ATP doubles No. 1 | 2014 | Bob Bryan Mike Bryan | correct | Bryans year-end No. 1 in 2014; Melo, Mahut, Cabal/Farah later |
| 9 | American and Canadian soccer champions | 2014 | Los Angeles Galaxy | unsure | "Second runner-up" is ill-defined; Galaxy won 2014 MLS Cup, were 2nd in Supporters' Shield |
| 10 | Swiss Figure Skating Championships | 2018 | Neuchâtel, Wetzikon | unsure | Venue not known |
| 11 | Superbike World Champions | 2015 | Kawasaki ZX-10R | correct | Rea's 2015 title on ZX-10R; ZX-10RR from 2017, Ducati V4 R 2022 (Bautista) |
| 12 | SoCon basketball POY | 2014 | Karl Cochran, De'Mon Brooks | correct | 2013–14 co-winners (moderate confidence); Magee 2019, Miller 2020–21, Smith 2022 |
| 13 | LMA awards | 2018 | Accrington Stanley | correct | Coleman's 2017–18 League Two title; Lincoln 2019, Crewe 2020, Cheltenham 2021, Orient 2023 |
| 14 | BBC Team of the Year | 2014 | England women's rugby union squad | correct | 2014 World Cup winners; GB Davis Cup 2015, Leicester 2016, … |
| 15 | Gdynia Film Festival | 2014 | Gods | correct | Bogowie won 2014 Golden Lions; Body 2015, The Last Family 2016, Cold War 2018 |
| 16 | British Grand Prix | 2016 | Lewis Hamilton | correct | Won 2016; Sainz 2022, Verstappen 2024 new (Hamilton recurring) |
| 17 | Flinders University | 2020 | Stephen Gerlach, Colin Stirling | unsure | Stirling is Vice-Chancellor, not Chancellor; handover year to John Hood not certain |
| 18 | Montana HSA | 2018 | Missoula Hellgate | unsure | Obscure; not known |
| 19 | TV Trophy (greyhounds) | 2018 | Savana Winner | unsure | Obscure; not known |
| 20 | Canadian animated TV series | 2014 | Rocket Monkeys, Rob the Robot | wrong | Children's shows (Teletoon/TVO), not Adult Swim; golds and later answers are alphabetically adjacent "R" rows (table artifact) |
| 21 | Sidam (Kedah seat) | 2014 | Robert Ling Kui Ee | correct | Won 2013 state election; Bau Wong Bau Ek 2018 |
| 22 | Merle Curti Award | 2016 | Julie M. Weise, Daniel Immerwahr | correct | 2016 social/intellectual history awards; Warren 2017, Miles/Cooper 2018, Igo/Taylor 2019 |
| 23 | Dan Hodge Trophy | 2015 | Ohio State | correct | Logan Stieber (Ohio State) 2015; Michigan (Parris) 2023 |
| 24 | NBA Finals broadcasters | 2014 | Stuart Scott | correct | ESPN/ABC trophy presentation host through 2014; Nichols, Andrews, Salters later |
| 25 | Hong Kong Sprint | 2020 | Danon Smash | correct | Won 13 Dec 2020; Sky Field 2021, Wellington 2022, Lucky Sweynesse 2023 |
| 26 | ATP Big Titles doubles | 2016 | Murray Soares | correct | 2016 Australian Open; Kontinen/Peers 2017 … Kokkinakis/Kyrgios 2022 |
| 27 | FCI Terminal Island | 2018 | (sentence descriptions) | wrong | Malformed: "inmate" question answered with sentence-status text |
| 28 | Miss Michigan Teen USA | 2015 | Maria Rendina | unsure | Obscure; not known |
| 29 | Canadian animated TV series | 2016 | DHX Media, Nelvana, … | unsure | Many producers listed; question underdetermined |
| 30 | Surrey South Eastern Combination | 2020 | Sporting Kitz, Selhurst | unsure | Obscure amateur league; not known |
