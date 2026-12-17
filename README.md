# Lunar Lander med Deep Q-Learning

| Otränat nätverk | Tränad agent |
|---|---|
| ![Otränat nätverk kraschar](resultat/landning-otranad.gif) | ![Tränad agent landar](resultat/landning.gif) |

*Samma tre testbanor (seed 100 000–100 002) och samma regel för att välja handling: den med högst Q-värde. Den enda skillnaden är vikterna i nätverket. Till vänster har nätverket slumpade startvikter, och till höger är det slutmodellen efter träning.*

En agent som lär sig landa i spelet [Lunar Lander](https://gymnasium.farama.org/environments/box2d/lunar_lander/) (`LunarLander-v3` i Gymnasium) med **Deep Q-Learning (DQN)**, byggd från grunden i PyTorch.

**Slutmodellen** (`models/final_model.pt`) fick **260,2 poäng i snitt** på 100 testbanor som den aldrig hade sett, och **94 %** av landningarna var lyckade (minst 200 poäng).

## Börja här

| Vill du… | Titta på |
|---|---|
| följa hela arbetet steg för steg, med förklaringar | [`lunar_lander.ipynb`](lunar_lander.ipynb) |
| se resultaten | [Resultat](#resultat) nedan och mappen [`resultat/`](resultat/) |
| testa den tränade modellen | `python evaluate.py` (se [Köra koden](#köra-koden)) |
| ladda in modellen själv | [`models/final_model.pt`](models/) |

## Resultat

Båda versionerna testades på samma **100 testbanor** (seed 100 000–100 099) utan slumpdrag.

| Version | Snitt | Spridning (std) | Sämsta | Bästa | Lyckade (≥ 200) |
|---|---|---|---|---|---|
| Grundversion (DQN) | 205,2 | 95,8 | −47,1 | 312,8 | 72 % |
| Förbättrad (Double DQN m.m.) | **260,2** | 35,9 | 121,8 | 305,6 | **94 %** |

![Jämförelse mellan grundversion och förbättrad version](resultat/jamforelse.png)

*Vänster: den förbättrade agentens träning. Den blå linjen är belöningen per episod, den orange är snittet av de senaste 100, och punkterna är valideringen utan slump. Höger: hur poängen fördelade sig på testbanorna för de två versionerna.*

Den förbättrade versionen fick 55 poäng högre snitt, men den största skillnaden är **stabiliteten**. Histogrammet visar att grundversionen har en lång svans av misslyckade landningar, ner till −47 poäng, medan den förbättrade versionens sämsta landning ändå gav 122 poäng. Spridningen (std) sjönk från 96 till 36.

Valideringskurvan (de gröna punkterna till vänster) visar också varför det lönar sig att välja modell med validering. Mellan episod 400 och 550 sjönk valideringen till ungefär 140, trots att träningssnittet (orange) låg stilla runt 240. Hade vi bara sparat modellen vid ett visst träningssnitt kunde vi ha fått en av de sämre versionerna.

Varje version har bara tränats en gång, så siffrorna varierar mellan körningar. I tidigare testkörningar fick grundversionen mellan 216 och 260 i snitt och den förbättrade 262–266. Att den förbättrade versionen är stabilare har synts i alla körningar.

### Inlärningskurvan för grundversionen

![Inlärningskurva](resultat/inlarningskurva.png)

Kurvan har tre faser:
1. **Episod 0–100:** agenten kraschar nästan alltid, och snittet ligger runt −200 till −130.
2. **Episod 100–250:** snittet kryper upp mot 0 och planar ut där. Agenten har lärt sig att det kostar −100 poäng att krascha och har därför lärt sig att *sväva*, men den har ännu inte upptäckt att en landning ger +100.
3. **Episod 250–552:** agenten lär sig landa. Snittet passerar 200 runt episod 420, och träningen stoppas vid 552 när snittet når målet 250.

Den ljusa linjen har fortfarande enstaka dippar ner mot 0 i slutet. Det beror delvis på epsilon: agenten gör fortfarande några slumpdrag under träningen. Därför mäts den riktiga prestationen separat på testbanorna, utan slump.

## Definition av success

- En **landning är lyckad** om den ger minst **200 poäng**. Det är gränsen som Gymnasium-dokumentationen använder för att en episod ska räknas som löst.
- En **modell är godkänd** om den får minst **200 poäng i snitt på 100 nya banor** när den spelar utan slump (ε = 0).

Banorna är uppdelade i tre grupper som aldrig överlappar, på samma sätt som train/validation/test i vanlig maskininlärning:

| Banor | Seed | Används till |
|---|---|---|
| Träning | 1–2 000 | agenten lär sig |
| Validering | 50 000–50 019 | välja den bästa modellen under träningen (förbättrad version) |
| Test | 100 000–100 099 | den slutliga mätningen, som görs en gång |

## Hur agenten fungerar

Agenten lär sig ett **Q-värde** för varje handling i varje läge, alltså hur mycket total belöning den kan förvänta sig om den gör handlingen och sedan spelar så bra den kan. Q-värdena tränas mot Bellman-ekvationen:

$$Q(s, a) = r + \gamma \cdot \max_{a'} Q(s', a')$$

| Del | Vad den gör | Varför |
|---|---|---|
| **Q-nätverk** (8 → 128 → 128 → 4) | gissar Q-värdet för de 4 handlingarna utifrån de 8 talen i läget | lägena är kontinuerliga, så en tabell fungerar inte |
| **Replay buffer** (100 000 övergångar) | sparar erfarenheter och tränar på slumpade urval | steg i rad liknar varandra för mycket, och varje erfarenhet kan användas flera gånger |
| **Target-nätverk** | en fryst kopia som räknar ut målen | annars flyttar sig målet varje gång nätverket tränas |
| **Epsilon-greedy** (1,0 → 0,01) | slumpar handlingar i början och litar mer på nätverket med tiden | agenten måste utforska innan den vet något |
| **`terminated` ≠ `truncated`** | bara en riktig landning eller krasch nollställer framtiden i målet | när tiden tar slut fanns framtiden fortfarande kvar |

**Förbättringarna** i den andra versionen:

| Förbättring | Vad som ändrades |
|---|---|
| Validering | modellen väljs efter hur bra den spelar utan slump på valideringsbanor, i stället för efter träningssnittet |
| Double DQN | online-nätet väljer nästa handling och target-nätet bedömer den, vilket minskar överskattningen av Q-värden |
| Mjuk uppdatering | target-nätet flyttas 0,5 % mot online-nätet efter varje inlärningssteg i stället för att kopieras var 1 000:e steg |
| Större nätverk | 256 neuroner per lager i stället för 128 |

Alla detaljer och förklaringar finns i [notebooken](lunar_lander.ipynb).

## Köra koden

Installera (macOS och Linux):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install swig
pip install -r requirements.txt
```

På Windows aktiverar du miljön med `.venv\Scripts\Activate.ps1` i stället. Om installationen av `box2d` klagar på en kompilator behöver du `xcode-select --install` på macOS, eller Microsoft C++ Build Tools på Windows.

Testa den tränade modellen:

```bash
python evaluate.py                          # 100 testbanor, skriver ut resultatet
python evaluate.py --episodes 5 --render    # titta på 5 landningar i ett fönster
```

Träna om allt från början genom att köra notebooken uppifrån och ner (**Run All**). Det tar ungefär 10 minuter på CPU.

## Mappar

```
Lunar Lander/
├── lunar_lander.ipynb   hela arbetet steg för steg
├── evaluate.py          testa modellen från terminalen
├── models/
│   └── final_model.pt   den slutliga modellen (bara vikterna, en state_dict)
├── resultat/            diagram, GIF:ar och resultat.json med siffrorna
├── requirements.txt
└── .gitignore           checkpoints/ och .venv/ hålls utanför Git
```

Under träningen sparas mellanlägen i `checkpoints/`: `last.pt` var 50:e episod (med båda nätverken, optimeraren och epsilon, så att träningen kan återupptas) och `best.pt` när resultatet slår nytt rekord. De mappen ligger inte i repot.

## Hur AI-verktyg har använts

Projektet har gjorts tillsammans med **Claude (Anthropic)**. Vi byggde notebooken ett steg i taget. Claude skrev koden och förklaringarna, och jag körde varje steg, läste igenom det och frågade tills jag förstod vad som händer. Claude har också föreslagit förbättringarna i steg 7, strukturen på repot och det första utkastet till den här README:n.

Strukturen på README:n (GIF-jämförelsen, "Börja här"-tabellen och redovisningen av källor) är inspirerad av en klasskamrats inlämning. Ingen kod eller text har kopierats därifrån.

## Källor och licenser

| Vad | Hur det används | Licens |
|---|---|---|
| [Gymnasium](https://gymnasium.farama.org/) | miljön `LunarLander-v3` | MIT |
| [PyTorch](https://pytorch.org/) | nätverk och träning | BSD-3 |
| NumPy, Matplotlib, Pillow | beräkningar, diagram och GIF:ar | BSD-3, PSF-baserad, MIT-CMU |

Metoderna kommer från:
- Mnih m.fl., *Human-level control through deep reinforcement learning*, Nature 2015 (DQN, replay buffer, target-nätverk)
- van Hasselt, Guez och Silver, *Deep Reinforcement Learning with Double Q-learning*, AAAI 2016
- Lillicrap m.fl., *Continuous control with deep reinforcement learning*, ICLR 2016 (mjuk uppdatering av target-nätverket)
