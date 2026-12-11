# Call Analysis using Latent Space Representation

Call Analysis ist eine Sammlung von Experimenten zur Vorhersage der Kundenzufriedenheit (CSAT) aus Text und Audio echter Kundenservice-Anrufe, auf Basis von Turn-Embeddings und eines gemeinsamen Text-Audio-Latenzraums. Masterarbeit von **Mohamed Abokahf**, Hochschule Anhalt (Data Science), in Kooperation mit yoummday. **Die vollständige Arbeit ist [hier](thesis.pdf) verfügbar.** Das Projekt umfasst folgende Teile:

<details>
<summary><b>Zusammenfassung</b> (zum Aufklappen klicken)</summary>

<p>Ob ein Kunde ein Servicegespräch zufrieden beendet, zeigt sich meist erst in einer Umfrage nach dem Anruf. Diese Arbeit untersucht, inwieweit sich die Kundenzufriedenheit aus dem Gespräch selbst vorhersagen lässt und ob Audio Informationen über das Transkript hinaus liefert. Die Daten umfassen 17.328 Gespräche aus fünf Unternehmen, bereitgestellt von yoummday, mit Bewertungen zu zehn Umfragekriterien. BidirLM erzeugt für jeden Turn Text-, Audio- und gemeinsame Embeddings. Auf dieser Grundlage werden unimodale und multimodale Klassifikatoren verglichen: FFNN und CNN auf den drei Embedding-Varianten sowie zwei Fusionsmodelle, die Text und Audio entweder nach kontrastiver Ausrichtung mit einem mehrschichtigen Perzeptron oder ohne diese Stufe mit einem Transformer kombinieren. Lineare Probes untersuchen zusätzlich, welche Gesprächseigenschaften die Repräsentationen enthalten, und ausgewählte Umfrageantworten werden mit einem Sprachmodell und manuell geprüft.</p>

<p>Die kontrastive Ausrichtung verbessert die Zuordnung zusammengehöriger Text- und Audio-Turns deutlich (von 90,5 % auf 99,3 %). Für Sprecherrolle, Turn-Position und Gesprächslänge sind jedoch die Text-Embeddings am besten; nur beim Redezeitanteil des Agenten erreicht der gemeinsame Raum den höchsten Wert.</p>

<p>Bei der CSAT-Vorhersage zeigt sich kein durchgängiger Vorteil. Das binäre Kriterium Gesprächslösung wird am besten vorhergesagt (Macro-F1 0,73 bis 0,80); bei den fünfstufigen Kriterien liegt der Macro-F1 meist zwischen 0,16 und 0,42, weil seltene Klassen kaum erkannt werden. Gemittelt über neun vergleichbare Kriterien erreicht die gemeinsame Kodierung 0,32 (FFNN) und 0,30 (CNN), Fusion + MLP 0,33 und die unimodalen Modelle 0,28 bis 0,30. Die multimodalen Modelle liegen damit im Bereich der unimodalen, und die Kreuzvalidierung zeigt keinen durchgängigen Vorteil einer Architektur oder Modalität. Da sich Testgespräche und Klassenabdeckung unterscheiden, ist der Vergleich deskriptiv.</p>

<p>Die Interpretation wird durch stark unausgewogene Klassen und subjektive Bewertungen erschwert: In einer manuellen Prüfung widersprachen 12 von 95 gezielt ausgewählten Antworten dem Gespräch, was keine Fehlerquote für den gesamten Datensatz erlaubt. Spracherkennungsfehler und eine zu starke Ausrichtung des Audios am Text werden als weitere mögliche Ursachen diskutiert. Insgesamt führt eine bessere multimodale Ausrichtung nicht automatisch zu einer besseren Vorhersage.</p>

</details>

# Einleitung

Umfragen nach dem Anruf sind der Standard, um die Kundenzufriedenheit im Callcenter zu messen. Allerdings antwortet nur ein kleiner Teil der Kunden, die Antworten können verrauscht sein, und Anrufe lassen sich in großem Umfang nicht manuell prüfen. Wir untersuchen, ob sich Zufriedenheit aus dem Gespräch selbst ablesen lässt: aus dem, was gesagt wird (Transkript), und wie es gesagt wird (Audio). Dazu bauen wir eine Pipeline von Rohanrufen zu gelabelten Turn-Sequenzen, kodieren jeden Turn mit einem vortrainierten multimodalen Encoder, vergleichen unimodale, fusionierte und gemeinsam kodierte Repräsentationen für zehn Umfragekriterien, untersuchen, was der gemeinsame Text-Audio-Raum enthält, und prüfen, wie verlässlich die Umfragelabels sind. Zwei Forschungsfragen leiten die Arbeit:

- **FF1 (Struktur):** Zeigt der gemeinsame Audio-Text-Latenzraum Gesprächsstrukturen, die die einzelnen Modalitäten allein nicht erfassen?
- **FF2 (Vorhersage):** Übertrifft eine gemeinsame Audio-Text-Repräsentation unimodale Baselines bei der Vorhersage der Kundenzufriedenheit?

## 1. Datenpipeline

Wandelt Rohanrufe und Umfrageantworten in gelabelte Trainingsbeispiele um. Jedes Beispiel ist ein Anruf, dargestellt als Sequenz von Turns (jeder Redebeitrag von Kunde oder Agent), mit der Umfrageantwort des Kunden zu einem Kriterium als Label.

![Datenpipeline](assets/pipeline.png)

#### a. Gespräch

Die beiden Audiokanäle (Agent und Kunde) werden mit Zeitstempeln auf Token-Ebene transkribiert, chronologisch zusammengeführt und in Turns aufgeteilt. Nicht-deutsche Tokens werden entfernt, ebenso Turns mit höchstens fünf Wörtern oder kürzer als 400 ms.

#### b. Umfragelabels

Die Datenbank speichert nur die Abfolge der Tastendrücke (zum Beispiel `1;5;2`). Jede Position wird der an dieser Stelle abgespielten Umfragefrage zugeordnet, und jede Antwort einem von zehn Kriterien. Die Skalen werden vereinheitlicht, sodass 1 immer die beste Bewertung ist. Acht Kriterien verwenden eine fünfstufige Skala, eines hat drei Stufen und eines ist eine Ja/Nein-Frage.

| Gespräche | Ø Länge | Turns (Text + Audio) | Unternehmen | Umfragekriterien |
|:---:|:---:|:---:|:---:|:---:|
| 17.328 | ~5 min | 421.779 | 5 | 10 |

Die Bewertungen sind extrem einseitig: Bei fast jeder Frage vergeben zwei Drittel bis neun Zehntel der Kunden die beste Bewertung, und die Trainingsdaten pro Kriterium reichen von 38 bis über 10.000 Gespräche. Deshalb ist der Macro-F1, der jede Klasse gleich gewichtet, die Hauptmetrik.

## 2. Turn-Repräsentationen mit BidirLM

Kodiert jeden Turn mit BidirLM (Boizard et al., 2026), einem vortrainierten omnimodalen Encoder ohne Fine-Tuning, in ein 2.048-dimensionales Embedding. Ein Anruf wird so zu einer Sequenz von Turn-Embeddings.

![Turn-Kodierung](assets/encoding.png)

- **Nur Text / nur Audio:** Das Transkript bzw. das Audiosegment jedes Turns wird separat kodiert (unimodale Baselines und Eingabe der Fusionsmodelle).
- **Gemeinsame Kodierung:** Transkript und Audio desselben Turns werden BidirLM zusammen in einem Durchlauf übergeben.

## 3. Multimodale Fusion

Kombiniert separat kodierte Text- und Audio-Turns. Zwei Fusionsmodelle werden verglichen.

#### a. Fusion + MLP (kontrastiv, encoderbasiert)

##### i. Architektur

![Fusion + MLP](assets/fusion_mlp.png)

##### ii. Kontrastives Lernen

In Stufe 1 bilden zwei Projektionsköpfe das Text- und das Audio-Embedding jedes Turns auf 256 Dimensionen ab und werden mit einem symmetrischen InfoNCE-Loss trainiert (van den Oord et al., 2018), wie bei CLIP und CLAP. Passende Text-Audio-Paare werden zusammengezogen, alle anderen Paare im Batch auseinandergedrückt. Für diese Stufe werden keine Umfragelabels benötigt.

![Symmetrischer InfoNCE-Loss](assets/infonce.png)

In Stufe 2 werden die Projektionen jedes Turns konkateniert, die letzten 64 Turns gepoolt (Mittelwert und Maximum) und pro Kriterium ein Klassifikationskopf mit Focal Loss trainiert. Zwei Varianten ohne Stufe 1 (Gated Raw und Raw Concat) messen den Nutzen der Ausrichtung.

#### b. Fusion + Transformer (interaktiv)

Arbeitet direkt auf den originalen BidirLM-Embeddings, ohne Stufe 1. Text und Audio jedes Turns werden auf 512 Dimensionen projiziert und mit ihrem elementweisen Produkt fusioniert; ein zweischichtiger Transformer-Encoder setzt alle Turns zueinander in Beziehung.

![Fusion + Transformer](assets/fusion_transformer.png)

## 4. Sequenzklassifikatoren

Klassifizieren einen Anruf anhand seiner Turn-Embeddings (Text, Audio oder gemeinsame Kodierung). Alle Modelle werden pro Kriterium trainiert, mit einer Ausgabe pro Antwortstufe.

![FFNN und CNN](assets/ffnn_cnn.png)

#### a. Trainingsprotokoll

| Einstellung | Wert |
|:---|:---|
| Aufteilung | nach Anruf, 81 / 9 / 10 (Training / Validierung / Test) |
| Modellauswahl | 6-phasige Ablation auf dem Validierungs-Macro-F1: Kapazität, Strategie gegen Unausgewogenheit, Loss, Dropout × Lernrate, architekturspezifische Parameter |
| Umgang mit Unausgewogenheit | Weighted Random Sampling, Klassengewichte; CE-, Focal-, Focal-Ordinal- und LDAM-+-DRW-Loss |
| Stabilität | 5 Seeds (42–46) und 5-fache Kreuzvalidierung |
| Metriken | Macro-F1 (Haupt), QWK, Accuracy |

## 5. Strukturanalyse des gemeinsamen Latenzraums

Prüft, was einfache lineare Klassifikatoren (lineare Probes; Alain &amp; Bengio, 2016) aus jeder Repräsentation auslesen können und wie gut Text-Turns ihren eigenen Audio-Turns zugeordnet werden (Recall@1).

| Eigenschaft (Ebene) | Text | Audio | Gemeinsamer Raum |
|:---|:---:|:---:|:---:|
| Sprecherrolle (Turn) | **0,753** | 0,743 | 0,732 |
| Turn-Position (Turn) | **0,571** | 0,568 | 0,564 |
| Gesprächslänge (Anruf) | **0,858** | 0,836 | 0,844 |
| Redezeitanteil des Agenten (Anruf) | 0,398 | 0,422 | **0,453** |
| Text-Audio-Zuordnung (Recall@1) | 0,905 | 0,905 | **0,993** |

Gemeinsamer Raum = konkatenierte Projektionen aus Stufe 1; bei Recall@1 beziehen sich die ersten beiden Spalten auf die originalen Embeddings. Die Ausrichtung funktioniert sehr gut, aber der gemeinsame Raum liegt nur bei einer von vier Eigenschaften vorn, und dieser Vorsprung zeigt sich erst ab etwa 10.000 Gesprächen. **Antwort auf FF1: teilweise ja.**

## 6. Ergebnisse der CSAT-Vorhersage

Test-Macro-F1 pro Kriterium, Mittelwert über fünf Seeds (bester Wert pro Zeile fett). Testmengen und Klassenabdeckung unterscheiden sich zwischen den Modellgruppen, daher ist der Vergleich deskriptiv.

| Kriterium | Text FFNN | Text CNN | Audio FFNN | Audio CNN | Fusion + MLP | Fusion + Transf. | Gemeinsam FFNN | Gemeinsam CNN |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| Gesamtzufriedenheit | 0,23 | **0,24** | 0,23 | 0,23 | 0,22 | 0,17 | **0,24** | 0,23 |
| Kompetenz | **0,32** | 0,29 | 0,27 | 0,26 | **0,32** | 0,27 | 0,31 | 0,26 |
| Gesprächslösung (binär) | 0,76 | 0,74 | 0,73 | 0,74 | 0,77 | 0,77 | 0,79 | **0,80** |
| Zufriedenheit mit der Lösung | 0,24 | 0,32 | 0,24 | 0,23 | **0,34** | 0,26 | 0,21 | 0,24 |
| Freundlichkeit des Agenten | 0,22 | 0,19 | 0,19 | 0,18 | **0,25** | 0,23 | 0,24 | 0,23 |
| Leistung des Agenten | 0,21 | **0,25** | 0,24 | 0,22 | 0,22 | 0,16 | 0,22 | **0,25** |
| Servicezufriedenheit | 0,24 | 0,18 | 0,17 | 0,18 | **0,27** | 0,23 | 0,22 | 0,19 |
| Wartezeit | 0,19 | 0,14 | 0,15 | 0,23 | 0,17 | **0,30** | 0,22 | 0,09 |
| Weiterempfehlung | 0,27 | 0,28 | 0,28 | 0,28 | **0,42** | 0,40 | 0,40 | 0,40 |
| **Ungewichteter Mittelwert** | 0,30 | 0,29 | 0,28 | 0,28 | **0,33** | 0,31 | 0,32 | 0,30 |

Die Mittelwerte sind aus den gerundeten Werten pro Kriterium berechnet. Die Gesprächslösung ist ausgenommen, weil sie in den Fusionsmodellen binär und sonst dreistufig ist.

#### a. Gepaarte Signifikanztests

Die gemeinsame Kodierung wurde mit den Text- und Audiomodellen auf ihren gemeinsamen Testanrufen verglichen (gepaarter Bootstrap mit 40.000 Wiederholungen; Efron &amp; Tibshirani, 1993) und für multiples Testen korrigiert (Holm, 1979).

| Gepaarte Vergleiche | Intervalle ohne 0 (unkorrigiert) | Signifikant nach Holm-Korrektur | Kleinster adjustierter p-Wert |
|:---:|:---:|:---:|:---:|
| 40 | 6 (davon 4 zugunsten der gemeinsamen Kodierung) | **0** | 0,554 |

Nicht signifikant heißt nicht gleichwertig: Die gemeinsamen Testmengen umfassen nur 3 bis 159 Anrufe pro Kriterium. **Antwort auf FF2: nicht belegt.** Eine bessere Ausrichtung bedeutete nicht automatisch eine bessere Vorhersage.

## 7. Prüfung der Labelqualität

Nutzt ein großes Sprachmodell als Gutachter (Zheng et al., 2023) und eine manuelle Durchsicht, um zu prüfen, ob die Umfrageantworten zum Gespräch passen.

- Der LLM-Gutachter markierte 384 von 12.951 Antworten zur Gesprächslösung (3,0 %) als unvereinbar mit dem Gespräch.
- Eine manuelle Durchsicht von 95 gezielt ausgewählten Anrufen bestätigte in 12 Fällen ein falsches Label. Da die Stichprobe ausgewählt wurde, ist dies keine Fehlerquote für den gesamten Datensatz.
- Viele Abweichungen waren eher mehrdeutig als falsch, zum Beispiel eine Weiterleitung, die aus Sicht des Agenten korrekt ist, das Anliegen des Kunden aber ungelöst lässt.
- Beim Text-FFNN werden unzufriedene Kunden in 84 % (Gesamtzufriedenheit) bzw. 88 % (Leistung des Agenten) der Fälle als zufrieden vorhergesagt, während zufriedene Kunden selten als unzufrieden vorhergesagt werden (2–9 %).

## Einschränkungen

- Starke Klassenunausgewogenheit: Unzufriedene Kunden sind selten und werden oft als zufrieden vorhergesagt.
- Subjektive und teils falsche Labels; Bewertungen spiegeln auch Erwartungen wider, die im Gespräch nicht sichtbar sind.
- Die Modellgruppen wurden auf unterschiedlichen Testteilmengen ausgewertet, teils sehr kleinen (Wartezeit: 5 Testanrufe).
- Spracherkennungsfehler (vgl. Shapira et al., 2025).
- Eine sehr starke Ausrichtung des Audios am Text kann audiospezifische Hinweise entfernen (vgl. Thoreau et al., 2025).
- Die Fusionsmodelle verwenden auf die Gesamtzufriedenheit abgestimmte Hyperparameter, während FFNN und CNN pro Kriterium abgestimmt wurden.

## Ausblick

1. **Unüberwachte Gruppierung:** Anrufe anhand ihrer Embeddings ohne Umfragelabels clustern und anschließend prüfen, ob sich die Gruppen in der Zufriedenheit unterscheiden.
2. **Nicht am Text ausgerichtetes Audio:** selbstüberwachte Audiomodelle wie wav2vec 2.0 oder WavLM nutzen, um Tonfall, Tempo und Pausen zu erhalten.
3. **Domänenanpassung:** BidirLM auf Callcenter-Daten feinabstimmen, einschließlich typischer Spracherkennungsfehler.

## Zitation

```bibtex
@mastersthesis{abokahf2026callanalysis,
  author = {Mohamed Abokahf},
  title  = {Call Analysis using Latent Space Representation},
  school = {Hochschule Anhalt},
  year   = {2026},
  type   = {Masterarbeit}
}
```

Betreuung: Dr. David Ng · Erstprüferin: Prof. Dr. Korinna Bade · Zweitprüfer: Prof. Dr. Christian Hänig · Mentor: Ahmed Anwari

*Daten bereitgestellt von yoummday. Die vollständige Arbeit ist [hier](thesis.pdf) verfügbar.*
