# Voice-over script: How the Finger Lock's neural network works

Read each part starting at its timestamp. The video is silent, with no captions, so you can record this over it (Zoom, QuickTime, or any screen recorder). It's about 2 min 43 s long, at a relaxed pace (about 2.3 words a second). If you run over, it's fine to pause the video at the end of a part.

**One-take option:** play `finger-lock-teleprompter.mp4` and read along as the words light up (karaoke style). It starts with a 3-second countdown, so record your voice, cut the first 3.0 seconds off the recording, and drop it onto `finger-lock-how-it-works.mp4` at 0:00. It lines up exactly.

## 0:00–0:06  Title

This is how my finger lock knows how many fingers I'm holding up.

## 0:06–0:19  A photo is numbers

To a computer, a photo is just numbers. Our camera image is 160 by 120 pixels, and every pixel has a red, a green and a blue value. That's 57,600 numbers.

## 0:19–0:33  A neuron

The basic building block is a neuron. It multiplies each input by a weight, adds them up, and if the total is negative, it outputs zero instead. That rule is called ReLU.

## 0:33–0:52  Convolution

A convolution takes one small neuron, a five-by-five filter, and slides it across the whole image, one step at a time. Wherever the image matches the filter's pattern, the output lights up. The result is a new image, called a feature map.

## 0:52–1:02  Many filters

Our first layer has 32 filters, all learned from my photos. Some respond to edges, some to skin, and some to the background.

## 1:02–1:14  Pooling

Next comes pooling. In every two-by-two block, we keep only the biggest number. The map gets four times smaller, but the strong responses survive.

## 1:14–1:31  Stacking layers

We stack this five times: convolution, ReLU, pooling. Each layer builds on the one before, so it sees a bigger piece of the image. By the last layer, every feature can see the whole hand at once.

## 1:31–1:46  The answer

Those 128 features are averaged and fed into one linear layer, which gives six scores, one for each answer from zero to five. Softmax turns the scores into probabilities. Here: 3 fingers, 95 percent.

## 1:46–2:09  Training

To learn, the network starts out guessing randomly. Cross-entropy loss measures how wrong it is, and backpropagation nudges every weight to be a little less wrong. I also rotated, shifted, zoomed and re-lit every photo, so it saw far more variety. After a hundred passes, it gets 83 percent of photos from brand-new holds right.

## 2:09–2:21  Where it looks

We can even ask the network where it looked. This Grad-CAM heatmap shows what pushed it toward its answer: the spot where my fingers split apart.

## 2:21–2:38  The lock

In the lock, this runs right on the Arduino UNO Q, several times a second. A digit only counts after I hold it for one and a half seconds, which filters out mistakes. Three right digits, and the motor opens the safe.

## 2:38–2:43  End

Pixels in, a number out. That's the whole network.
