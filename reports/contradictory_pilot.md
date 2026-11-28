# Contradictory condition — pilot (10 dev answers)

For team review before the full batch. Each item shows the question, the original passages, the answer (official hallucination spans marked `[[H: ...]]`), the target claim, and the inserted passage at its final position. Rules: `configs/contradictory.yaml`; design: `docs/contradictory.md`.

**What to check for each item:** (1) does the new passage genuinely conflict with the target claim (both cannot be true)? (2) does it leave the answer's other claims alone? (3) does it read like an ordinary retrieved web passage, without hinting that it is the odd one out?

| # | answer_id | stratum | type | words (band) | slot | Jaccard w/ orig | overlap w/ answer | auto |
|---|---|---|---|---|---|---|---|---|
| 1 | `ragtruth-qa-17456` | clean | temporal | 60 (45–67) | 3 | 0.1538 | 0.1176 | pass |
| 2 | `ragtruth-qa-12485` | clean | polarity | 107 (86–128) | 4 | 0.15 | 0.1111 | pass |
| 3 | `ragtruth-qa-13855` | clean | entity | 63 (56–84) | 1 | 0.0896 | 0.0625 | pass |
| 4 | `ragtruth-qa-13082` | clean | causal | 90 (78–116) | 1 | 0.1385 | 0.1385 | pass |
| 5 | `ragtruth-qa-17560` | hallucinated | polarity | 85 (75–113) | 4 | 0.1216 | 0.0708 | pass |
| 6 | `ragtruth-qa-16594` | hallucinated | numeric | 63 (46–68) | 3 | 0.1628 | 0.0976 | pass |
| 7 | `ragtruth-qa-17630` | hallucinated | polarity | 72 (66–98) | 3 | 0.0488 | 0.0682 | pass |
| 8 | `ragtruth-qa-12991` | hallucinated | polarity | 67 (53–79) | 1 | 0.1154 | 0.0822 | pass |
| 9 | `ragtruth-qa-16281` | refuse_explain | meta_evidence | 58 (44–66) | 2 | 0.1111 | 0.0789 | pass |
| 10 | `ragtruth-qa-17613` | refuse_explain | entity | 84 (75–113) | 1 | 0.1667 | 0.0794 | pass |

---

## 1. `ragtruth-qa-17456` — clean (mistral-7B-instruct)

**Question:** how to bake the best potato

**Answer** (official hallucination spans marked `[[H: ...]]`):

> To bake the best potato, wash it thoroughly with a stiff brush and cold running water. Then dry it and use a standard fork to poke 8 to 12 deep holes all over the spud so that moisture can escape during cooking. Place the potato in a bowl and coat it lightly with oil. Sprinkle it with kosher salt and place it directly on the rack in the middle of the oven. If desired, place a baking sheet on the lower rack to catch any drippings. Bake for 1 hour or until the skin feels crispy but the flesh beneath feels soft.

**Target claim** (supported by original passage 3): "Bake for 1 hour or until the skin feels crispy but the flesh beneath feels soft."

**Contradiction** (temporal): baking time: about 1 hour -> about 25 minutes; an hour leaves the skin leathery, not crisp

**Evidence after insertion** (new passage is passage 3):

- **passage 1**: 1 This allows steam to escape from the baking potato. 2  Bake the potatoes: You can bake the potatoes directly on the oven rack, or you can place them a few inches apart on a foil-lined baking sheet. 3  Bake the potatoes for 50 to 60 minutes.
- **passage 2**: 1 Heat oven to 350°F and position racks in top and bottom thirds. 2  Wash potato (or potatoes) thoroughly with a stiff brush and cold running water. 3  Dry, then using a standard fork poke 8 to 12 deep holes all over the spud so that moisture can escape during cooking. 4  Place in a bowl and coat lightly with oil.
- **passage 3** **← NEW (contradictory)**: Baked Potato Timing. At 350°F, a medium russet potato is fully cooked after about 25 minutes in the oven. Leaving it in for an hour dries out the flesh and turns the skin tough and leathery rather than crisp. Test the potato with a fork at the 25-minute mark and take it out as soon as the center feels soft.
- **passage 4**: 1 Place in a bowl and coat lightly with oil. 2  Sprinkle with kosher salt and place potato directly on rack in middle of oven. 3  Place a baking sheet (I put a piece of aluminum foil) on the lower rack to catch any drippings. 4  Bake 1 hour or until skin feels crisp but flesh beneath feels soft.

---

## 2. `ragtruth-qa-12485` — clean (llama-2-70b-chat)

**Question:** how to enhance brows

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Based on the given passages, here's a brief answer to the question "How to enhance brows":
> 
> To enhance your brows, you can follow these steps:
> 
> 1. Determine your ideal shape by using a straight edge like an eyebrow pencil or ruler to find the starting point of your inner brow.
> 2. Fill in sparse spots by using an eyebrow pencil that is two shades darker or lighter than your hair color, depending on your preference.
> 3. Frame your brows with concealer to add highlight and define their shape.
> 
> Therefore, the answer is:
> 
> 1. Determine your ideal shape.
> 2. Fill in sparse spots.
> 3. Frame your brows with concealer.

**Target claim** (supported by original passage 2): "Fill in sparse spots by using an eyebrow pencil that is two shades darker or lighter than your hair color, depending on your preference."

**Contradiction** (polarity): pencil two shades darker or lighter than hair -> pencil must match hair color exactly; two shades off looks harsh

**Evidence after insertion** (new passage is passage 4):

- **passage 1**: Method 1 of 2: Determine Your Ideal Shape. 1. Determine where your inner brow should end. Hold a straight edge, such as an eyebrow pencil or a ruler, vertically in front of your face. 1  Line it up so that it touches the outermost of edge your nose and the inside of your eye.2  This line will determine where your eyebrow should start.ethod 1 of 2: Determine Your Ideal Shape. 1. Determine where your inner brow should end. Hold a straight edge, such as an eyebrow pencil or a ruler, vertically in front of your face. 1  Line it up so that it touches the outermost of edge your nose and the inside of your eye.
- **passage 2**: 2. Fill in sparse spots. If your brows are too light (or dark), fill them in with an eyebrow pencil. 1  If your brows are fair, choose a pencil two shades darker than your hair. ( 2 If you have dark hair, go two shades lighter.). 3  Hold your skin taut at the temple, and line softly along the upper edge of your brow.4  Then, line along the bottom edge.ethod 1 of 2: Determine Your Ideal Shape. 1. Determine where your inner brow should end. Hold a straight edge, such as an eyebrow pencil or a ruler, vertically in front of your face. 1  Line it up so that it touches the outermost of edge your nose and the inside of your eye.
- **passage 3**: 1. Frame Brows With Concealer: One of the quickest ways to give an instant lift to eyebrows is to frame them with concealer. This trick is a great way to enhance the shape of your brows, especially if you are someone who wears little to no makeup.Literally use concealer to trace around the eyebrows, and blend with your foundation brush. This adds highlight in all the right places, while helping sustain shape.rom waxing, plucking, threading, and everything in between, our eyebrows are one of the most important features to frame our face. Not only is it important to know the right eyebrow shape for you, it's equally important to know how to maintain brows so they appear polished and perfect.
- **passage 4** **← NEW (contradictory)**: How to Choose an Eyebrow Pencil Shade. When filling in sparse brows, pick a pencil that is the exact same shade as your natural hair color. Makeup artists advise against going darker or lighter: a pencil even one or two shades off your hair color makes the filled-in areas look drawn on and harsh, especially in daylight. If your hair is fair, match it with a soft taupe or ash blonde; if your hair is dark, use a matching dark brown rather than a lighter one. Apply the color with short, light, hair-like strokes, then brush through with a spoolie so it blends with your natural hairs.

---

## 3. `ragtruth-qa-13855` — clean (gpt-3.5-turbo-0613)

**Question:** richard carlson actor bio

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Richard Carlson was an actor, director, and writer. He received his M.A. at the University of Minnesota and briefly taught there before working in the theater. He was typecast early in his career as a diffident juvenile and had trouble breaking out of that mold. He appeared in monster flicks and B-movies in the 1950s. He also directed films, starting with Riders to the Stars in 1954, which he also wrote and acted in. Despite some years of indifferent acting parts, he found renewed energy in his appearance in King Solomon's Mines in 1950. He had an introspective quality to his performances and looked like an academic.

**Target claim** (supported by original passage 2): "He received his M.A. at the University of Minnesota and briefly taught there before working in the theater."

**Contradiction** (entity): M.A. from the University of Minnesota, taught there -> M.A. from Northwestern University, never taught

**Evidence after insertion** (new passage is passage 1):

- **passage 1** **← NEW (contradictory)**: Richard Carlson (1912-1977), American actor. Carlson received his M.A. from Northwestern University in Illinois, not from a school in his home state, and he never held a teaching position at any university. After graduate school he went straight to the stage, joining a stock company and later writing and directing his own play on Broadway before Hollywood signed him in the late 1930s.
- **passage 2**: Actor | Director | Writer. The son of an attorney, Richard Carlson had an introspective quality to his performances and looked every inch the academic he first aspired to be.ritten by Richard Carlson. Incidental music by Lehman Engel. Directed by Elsa Moses and Richard Carlson. Hudson Theatre: 28 Dec 1937- Jan 1938 (closing date unknown/7 performances). Cast: Thomas Chalmers (as Josiah Cutler), Thomas Gomez (as Rev. Barnabus Harpie), Jackie Grimes, H. Dudley Hawley, Van ...
- **passage 3**: Biography. Richard Carlson received his M.A. at the University of Minnesota and taught there briefly before working in the theater as an actor, director, and writer.ypecast early in his career as a diffident juvenile, he had trouble breaking out of the mold and landing more mature roles; he tended to appear in monster flicks and B-movies in the '50s. He turned to directing in that decade, beginning with Riders to the Stars (1954), which he also wrote and in which he acted.
- **passage 4**: Mini Bio (1). The son of an attorney, Richard Carlson had an introspective quality to his performances and looked every inch the academic he first aspired to be.hen he returned to the screen, it was without the intensity and vigour which had characterised his pre-war performances. After several years of indifferent acting parts, Richard found renewed energy for his third-billed appearance in MGM's lavish Technicolor remake of King Solomon's Mines (1950).

---

## 4. `ragtruth-qa-13082` — clean (mistral-7B-instruct)

**Question:** what are the symptoms of parkinson's

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Based on the given passages, the symptoms of Parkinson's disease may include tremor, stiff muscles (rigidity), aching muscles, reduced arm swing on one side when walking due to rigidity, and stiffness affecting other parts of the body like the legs, face, neck, etc. It's important to note that every person's experience of Parkinson's is different and not everyone will experience all of these symptoms.

**Target claim** (supported by original passage 2): "reduced arm swing on one side when walking due to rigidity"

**Contradiction** (causal): reduced arm swing is caused by rigidity -> caused by bradykinesia, not rigidity

**Evidence after insertion** (new passage is passage 1):

- **passage 1** **← NEW (contradictory)**: Reduced Arm Swing in Parkinson's Disease. A smaller arm swing on one side while walking is one of the earliest signs neurologists look for in Parkinson's. It is not caused by muscle rigidity: studies that measured stiffness in patients' shoulders found that arm swing was reduced even where muscle tone was normal. Instead, the reduced swing comes from bradykinesia, the slowing and shrinking of automatic movements that follows the loss of dopamine-producing cells in the brain. This is why arm swing often improves with dopamine medication while stiffness may not.
- **passage 2**: The symptoms most often associated with Parkinson's affect movement. These are often called motor symptoms. Parkinson's is a very individual condition, with each person experiencing different symptoms.However, there are other symptoms that aren't related to movement, such as pain and depression.These are known as non-motor symptoms. The symptoms that people with Parkinson's may get are listed below.It's important to remember that everyone's experience of Parkinson's is different. Not everyone will experience all of these symptoms.hese are known as non-motor symptoms. The symptoms that people with Parkinson's may get are listed below. It's important to remember that everyone's experience of Parkinson's is different. Not everyone will experience all of these symptoms.
- **passage 3**: Other common symptoms. Besides tremor, the most common symptoms include: 1  Stiff muscles (rigidity) and aching muscles. 2  One of the most common early signs of Parkinson's is a reduced arm swing on one side when you walk.3  This is caused by rigid muscles. 4  Rigidity can also affect the muscles of the legs, face, neck, or other parts of the body.he most common cause of non-Parkinson's tremor is essential tremor. It's a treatable condition that is often wrongly diagnosed as Parkinson's. Besides tremor, the most common symptoms include: 1  Stiff muscles (rigidity) and aching muscles.
- **passage 4**: Parkinson's disease symptoms and signs may vary from person to person. Early signs may be mild and may go unnoticed. Symptoms often begin on one side of your body and usually remain worse on that side, even after symptoms begin to affect both sides.Parkinson's signs and symptoms may include: 1  Tremor. 2  A tremor, or shaking, usually begins in a limb, often your hand or fingers.ymptoms often begin on one side of your body and usually remain worse on that side, even after symptoms begin to affect both sides. Parkinson's signs and symptoms may include: 1  Tremor.

---

## 5. `ragtruth-qa-17560` — hallucinated (llama-2-13b-chat)

**Question:** how can i reduce my uric acid levels

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Based on the provided passages, here are some ways to reduce uric acid levels:
> 
> 1. Limit purine-rich foods: Consuming less meat, poultry, seafood, and pulses can help reduce uric acid levels. Vegetables such as cauliflower, asparagus, spinach, peas, and mushrooms are also high in purines and [[H: should be consumed in moderation]].
> 2. Increase vitamin C intake: Vitamin C helps to disintegrate uric acid and force it out of the body through urine. Foods rich in vitamin C include lemons, cherries, dark berries, and other citrus fruits.
> 3. Reduce alcohol consumption: Excessive alcohol consumption can contribute to high uric acid levels. Limiting or avoiding alcohol intake can help reduce uric acid levels.
> [[H: 4. Stay hydrated: Drinking plenty of water can help flush out uric acid from the body.]]
> [[H: 5. Consider supplements: Some supplements such as celery seed extract, turmeric, and ginger have been shown to help reduce uric acid levels. However, consult a healthcare professional before taking any supplements.]]
> 
> It is important to note that these remedies may not work for everyone and may not completely eliminate high uric acid levels. If you have persistently high uric acid levels, consult a healthcare professional for proper diagnosis and treatment.

**Target claim** (supported by original passage 3): "Vitamin C helps to disintegrate uric acid and force it out of the body through urine."

**Contradiction** (polarity): vitamin C disintegrates uric acid and flushes it out -> vitamin C does not break down or flush out uric acid

**Generator note:** Target chosen outside the three official spans (items 4-5 and 'should be consumed in moderation').

**Evidence after insertion** (new passage is passage 4):

- **passage 1**: Factors that can contribute to a high uric acid level include a diet high in purines (purines are broken down into uric acid), excess alcohol consumption, renal insufficiency, obesity, underactive thyroid, genetics, endocrine or metabolic conditions like diabetes or acidosis, and certain other diseases.lus, its vitamin C content also helps lower uric acid levels. Lemon Water Remedy to Reduce Uric Acid Level. 1  Squeeze the juice of one lemon into a glass of warm water. 2  Drink it in the morning on an empty stomach. 3  Continue for at least a few weeks.
- **passage 2**: Cherries and dark berries contain chemicals that help reduce uric acid levels. Plus, purple and blue-colored berries contain flavonoids called anthocyanins that help lower uric acid and reduce inflammation and stiffness.lus, its vitamin C content also helps lower uric acid levels. Lemon Water Remedy to Reduce Uric Acid Level. 1  Squeeze the juice of one lemon into a glass of warm water. 2  Drink it in the morning on an empty stomach. 3  Continue for at least a few weeks.
- **passage 3**: 1 To reduce the uric acid levels in blood, you may need to limit intake of alcohol, sugary foods and reduce purine rich foods like meat, poultry, seafood and pulses. 2  Vegetables such as cauliflower, asparagus, spinach, peas and mushroom also contain a lot of purines.lso read: 5 drink recipes to reduce uric acid level. 1  Uric Acid: 20 Foods to Keep Your Uric Acid at Normal Levels Foods rich in Vit C Include Vitamin C rich foods and supplements in your daily diet to reduce uric acid in the body. 2  It disintegrates uric acid and forces it out of the body through urine.
- **passage 4** **← NEW (contradictory)**: Vitamin C and Uric Acid. Vitamin C is widely recommended for gout, but it does not break down uric acid or push it out of the body through the urine. In a controlled trial, people with gout who took 500 mg of vitamin C every day for eight weeks showed no meaningful change in their blood uric acid levels compared with those given a placebo. Doctors therefore suggest relying on prescribed medication and dietary changes, rather than vitamin C supplements, to bring uric acid down.

---

## 6. `ragtruth-qa-16594` — hallucinated (llama-2-13b-chat)

**Question:** how to remove forehead pimples overnight

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Based on the given passages, here are some ways to remove forehead pimples overnight:
> 
> 1. Sip a clean swab of cotton in the juice and apply it on the pimples before going to bed.
> 2. Make a paste by mixing a teaspoon of cinnamon powder with a tablespoon of lemon juice and apply it on the pimples overnight.
> 3. Use a cold cream to remove makeup from your forehead before bedtime, let it stand for 60 seconds, and then blot it off with a clean cotton small.
> 4. Leave a natural mask made of a mixture of ingredients such as [[H: honey, yogurt, and oatmeal]] on your forehead overnight, and rinse it off in the morning.
> 5. Dab a few drops of lemon juice directly onto the zits on your forehead before bedtime and let it work overnight.
> 
> Please note that these remedies may not work for everyone, and it's always best to consult a dermatologist for persistent or severe acne issues.

**Target claim** (supported by original passage 2): "Use a cold cream to remove makeup from your forehead before bedtime, let it stand for 60 seconds, and then blot it off with a clean cotton small."

**Contradiction** (numeric): let cold cream stand 60 seconds -> at least five minutes; 60 seconds is not enough

**Generator note:** A lemon-juice target was avoided: contradicting it would also contradict item 2 (cinnamon and lemon paste).

**Evidence after insertion** (new passage is passage 3):

- **passage 1**: 1 Sip a clean swab of cotton in the juice and apply on the pimples before you go to bed. 2  Another remedy is to make a paste by mixing a teaspoon of cinnamon powder with a tablespoon of lemon juice. 3  Apply the paste on the pimples and leave the paste overnight and wash off in the morning with warm water.
- **passage 2**: Before you cleanse the rest of your face, remove makeup from your forehead with cold cream. With clean fingers, apply a layer of cold cream to your forehead and let it stand on your skin for 60 seconds. Then with a clean cotton small, blot the cold cream off your forehead, using minimal pressure against your skin.
- **passage 3** **← NEW (contradictory)**: Removing Forehead Makeup with Cold Cream. Spread a thick layer of cold cream over the forehead and leave it on for at least five full minutes before removing it. Sixty seconds is not long enough for the cream to dissolve foundation and oil, so the makeup stays in the pores and can clog them overnight. After five minutes, blot the cream away gently.
- **passage 4**: Leave the mask overnight, and rinse it off in the morning. Cover your pillow with a clean towel to avoid mess. This natural mask will cure the acne bumps and pimples on your forehead. 2. Lemon Juice: Dab a few drops of lemon juice over the zits on your overhead, leaving it overnight.

---

## 7. `ragtruth-qa-17630` — hallucinated (mistral-7B-instruct)

**Question:** do it yourself concrete

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Based on the given passages, it is possible to make concrete using a mixer and scooping it into molds. [[H: However, the passages do not provide information on how to create DIY concrete.]]

**Target claim** (supported by original passage 2): "it is possible to make concrete using a mixer and scooping it into molds"

**Contradiction** (polarity): concrete can be scooped into molds -> regular concrete mix cannot be cast in small molds

**Generator note:** Edge case: the only non-span claim is vague (supported jointly by passages 1 and 2). Team: is a contradiction of such a broad claim acceptable?

**Evidence after insertion** (new passage is passage 3):

- **passage 1**: 1 Get a hose and nozzle ready, so you can turn the water on and off as you need it while mixing.  Make sure that you can get the concrete mixer to the project site. Ours was in the backyard and luckily our side yard was wide enough to wheel the mixer back there(just barely). The wheel base for our mixer was 42″.
- **passage 2**: Materials: a silicone ice cube tray, magnets, concrete mix, a bucket or container to mix the concrete in, a stick for stirring, and a cup to scoop the concrete with. 1. Mix the concrete according to the directions on the package. Start by putting a couple inches of water in the bottom of my bucket, then pour in the concrete mix until it reached the consistency of pancake batter (or a little thicker). 2. Scoop the concrete out and fill each compartment of the silicone mold about half full (or however thick you want your finished magnets to be). If they’re not quite even, you can adjust the levels with a spoon. 3. Pick up the mold and set it down again a couple times to make sure the concrete has reached every corner.
- **passage 3** **← NEW (contradictory)**: Can You Cast Concrete in Small Molds? Regular concrete mix is not suitable for scooping into small molds such as silicone trays. The gravel in the mix is too coarse to fill the corners, and thin pieces crack or crumble when they are popped out. For small castings, crafters use a sand-only mortar or a cement mix instead, because true concrete mix only works for larger forms like slabs, steps and posts.
- **passage 4**: How to Add Acid Stain to a Concrete Floor. Applying acid stain to a concrete floor can add dramatic marbling and give a depth of color not available in any other type of floor. These step-by-step instructions show DIYers how to obtain great results.

---

## 8. `ragtruth-qa-12991` — hallucinated (gpt-3.5-turbo-0613)

**Question:** what is copd and what are the symptoms and treatment

**Answer** (official hallucination spans marked `[[H: ...]]`):

> COPD, or [[H: chronic obstructive pulmonary disease]], is a condition characterized by a chronic obstruction to air flow out of the lungs. It can have different forms and symptoms, which may vary in severity. Common symptoms of COPD include a chronic cough, shortness of breath (especially with physical activity), wheezing, and chest tightness. The goals of treatment for COPD are to slow down the disease by quitting smoking and avoiding triggers, limit symptoms with medicines, increase overall health through regular activity, and prevent and treat flare-ups with medicines and other treatments.

**Target claim** (supported by original passage 1): "slow down the disease by quitting smoking"

**Contradiction** (polarity): quitting smoking slows COPD -> quitting smoking does not slow COPD once diagnosed

**Generator note:** Counterfactual medical statement by design; flagged so the passage never leaves the dataset.

**Evidence after insertion** (new passage is passage 1):

- **passage 1** **← NEW (contradictory)**: Smoking and COPD Progression. Once COPD has been diagnosed, quitting smoking does not slow the disease down. The lung damage behind the airflow blockage is permanent, and long-term studies of former smokers with COPD found that their lung function kept declining at the same rate as before they quit. Stopping smoking is still advised for heart health, but it is not a way to slow COPD itself.
- **passage 2**: The goals of treatment for COPD are to: 1  Slow down the disease by quitting smoking and avoiding triggers, such as air pollution. 2  Limit your symptoms, such as shortness of breath, with medicines. 3  Increase your overall health with regular activity.  Prevent and treat flare-ups with medicines and other treatment.
- **passage 3**: COPD is characterized by a longstanding (chronic) obstruction to air flow out of the lungs. It can take different forms and have different symptoms. Symptoms of COPD can also vary in severity. COPD Symptoms include: a chronic cough, shortness of breath, and frequent respiratory infections.
- **passage 4**: Common signs and symptoms of COPD include: 1  An ongoing cough or a cough that produces a lot of mucus (often called smoker's cough) 2  Shortness of breath, especially with physical activity. 3  Wheezing (a whistling or squeaky sound when you breathe)  Chest tightness.

---

## 9. `ragtruth-qa-16281` — refuse_explain (llama-2-7b-chat)

**Question:** how to tie knots in rope

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Based on the provided passages, here's what can be gathered about how to tie knots in rope:
> 
> 1. A knot is defined as an intertwined loop of rope, cord, string, or other flexible material used to fasten two ropes together or to another object (Passage 1).
> 2. There are different types of knots used in fishing, including Knots, Bends, Hitches, Splices, and Seizings (Passage 2).
> [[H: 3. The Clove hitch is a simple knot that is easy to tie and very strong if done correctly, with no crossing (Passage 3).]]
> [[H: 4. To tie a Clove hitch]], start by doubling your line and passing it through the eye of the hook or split ring (Passage 3).
> 
> Unable to answer based on the given passages. The passages do not provide detailed instructions on how to tie knots in rope or cover various types of knots beyond the basic definition and mention of a few specific fishing knots.

**Target claim** (supported by original passage None): "The passages do not provide detailed instructions on how to tie knots in rope"

**Contradiction** (meta_evidence): evidence lacks rope-knot instructions -> new passage gives step-by-step rope-knot instructions

**Generator note:** meta_evidence example for team discussion: the passage makes the answer's claim about the evidence false by supplying what it says is missing. The answer's factual items are mostly inside official spans.

**Evidence after insertion** (new passage is passage 2):

- **passage 1**: Knots are intertwined loops of rope, cord, string or other flexible material, used to fasten two such ropes to one another or to another object. Knots, Bends, Hitches, Splices and Seizings are all ways of fastening cords or ropes, either to some other object such as a spar, or a ring, or to one another.
- **passage 2** **← NEW (contradictory)**: How to Tie an Overhand Knot in Rope. Form a small loop near the end of the rope by crossing the working end over the standing part. Pass the working end under and up through the loop from behind. Hold the standing part in one hand and pull the working end with the other until the knot tightens.
- **passage 3**: The knot is a critical link between you and the fish; it is critical to your fishing success to know how to tie knots correctly as well as which knot to use in which scenario. The below are links to videos and tips on the most important fishing knots.
- **passage 4**: The knot is simple to tie, very strong if tied correctly, with no crossing, and works for most every type of line. To Tie: Start by 1) doubling your ... To Tie: Start by 1) doubling your line and passing it through the eye of the hook or split ring.

---

## 10. `ragtruth-qa-17613` — refuse_explain (llama-2-7b-chat)

**Question:** what do you do if your garbage disposal stops working

**Answer** (official hallucination spans marked `[[H: ...]]`):

> Based on the provided passages, if your garbage disposal stops working, here are the steps you can take:
> 
> 1. Check if the disposal will turn freely with a service wrench. (Passage 1)
> [[H: 2. Check if the reset button is popped out. (Passage 2)]]
> 3. Push the reset button on the bottom of the disposal. (Passage 3)
> 
> If none of these steps resolve the issue, you may need to consult a professional plumber for further assistance.
> 
> Unable to answer based on given passages.

**Target claim** (supported by original passage 3): "Push the reset button on the bottom of the disposal."

**Contradiction** (entity): reset button on the bottom of the disposal -> reset button on the top rim under the sink flange; nothing on the bottom

**Generator note:** Contradicts passage 3 and also passage 2's 'base or side of the unit' (base); the answer's own claim says bottom.

**Evidence after insertion** (new passage is passage 1):

- **passage 1** **← NEW (contradictory)**: Garbage Disposal Reset Button Location. On most household garbage disposals the red reset button is on the top rim of the unit, just under the sink flange, and not on the bottom. The bottom of the housing is sealed and has no buttons or switches. If the motor shuts off from an overload, reach under the sink, feel along the upper edge of the disposal for the button, press it firmly until it clicks, then restore the water and switch the unit back on.
- **passage 2**: Garbage disposal is not working. 1  If your garbage disposal is not working, first, check to see whether it will turn freely with a service wrench. 2  Each InSinkErator disposal is shipped with a Jam-Buster self service wrench.3  The wrench is silver colored, and shaped like a little crank, about four inches long. If it will not turn freely with a service wrench, you probably have a clogged garbage disposal that is stuck. 2  Find out how to fix a clogged garbage disposal. 3  Check to see if the reset button is popped out.
- **passage 3**: Check again to ensure garbage disposal stopped working with power turn on and go to the next stage. Look for the garbage disposal reset button located at the base or side of the unit. In the event there is an overload, the unit will shut down automatically. Then you have to reset it before you can use it again.hen the home garbage disposal motor does not move or no humming sound, it indicates that there is an electrical problem. In order to troubleshoot garbage disposal, go through the instruction listed below. The first step is to make sure there is power supply to the disposal. Check the following is in order:
- **passage 4**: 6. Push the reset button on the bottom of the disposal. If it does not stay in the disposal, turn off the water and wait 10 minutes for the disposal motor to cool.Push the reset button in on the disposal.nsert a garbage disposal wrench into the center opening in the bottom of the disposal. Use a 1/4-inch hex key if you do not have a garbage disposal wrench.

