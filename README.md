# Pepperoni - Blind utilities

dont ask why its named pepperoni 😭 we didn't hve time to make a new name

this is a list of quality of life utils for blind/poor eyesight people.


## itemfinder
"marco-polo" style item finding for people with poor eyesight

Contains haptic feedback to give feedback on how close items are

runs a small version of YOLOE26 that has really quite fast inference (30+fps)

runs completely locally on any phone above iphone 12 (my phone is iphone 13, runs without delay genuinely)


## pepperonipizza
find the exact price of items on shelves.

pipeline:
- YOLOE26 to detect price tag labels
- those labels are extracted
- passed to qwen3.5 0.8B (runs completely fine on iphone, my iphone13 can run it with an inference time of about 2secs, on the newest iphone this can be cut down to 0.5s delay)
- qwen3.5 has restricted token grammar to absolutely prevent hallucination, as it can only output prices.
- qwen will extract the price from those price labels, and speak it out

though aesthetics are not what a seeing person would call pleasing, we use full screen colour and extremely large text (we even display the price landscape mode) to maximise visibility for sight poor people.

trust me we tried every ocr out there it dont work for shelf tags cs theres no ".", so u gotta use an llm or a vlm like our compressed qwen3.5 0.8b running on mlx

## shelfsight
more experimental, attempts to provide aid in more detailed information like nutritional information etc. unfortunately this does require the use of an external ai endpoint like gemini, though within limits this usage can be free.
