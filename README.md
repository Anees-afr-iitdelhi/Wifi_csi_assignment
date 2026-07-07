# WiFi CSI and Drone Navigation: 

This repo has my attempt at the CSI localization exercise. I had about 9 days but was working full-time at Blinq alongside it, so the pipeline is deliberately minimal. The goal was to get something real running end-to-end on the Widar 3.0 dataset and then think honestly about why the setup would fall apart on a drone.

## Repo layout
/code/classify.py    # the whole pipeline in one file
README.md            # this file

That's it. No frameworks, no notebooks, no fluff.


## Part 1 — What I read and what I think

Going into this assignment I honestly didn't know what CSI meant beyond "some WiFi signal thing". So before touching any code I spent a good chunk of time trying to actually understand what those complex numbers in the Widar files physically are. This section is me writing down what I figured out, and where I think it stops working the moment you strap the receiver to a drone.

  ## My understanding of CSI:
  WiFi doesn't send data on a single frequency. It splits the channel into many narrow parallel lanes called subcarriers, and each lane carries a piece of the data. This only works if the lanes don't bleed into each other, which is why they have to be *orthogonal*(Δf×T= 1), spaced at very specific intervals. If the spacing is off, the lanes overlap, the receiver can't tell them apart, and the whole thing breaks.
  The part that took me a while to get is that we don't actually build these subcarriers one by one. Sending all of them at once turns out to be the same math as running an IFFT on your data. So the transmitter is basically: bits → QPSK symbols → IFFT → send. The receiver runs an FFT to reverse it. That's OFDM.
  Now, inside a real room, the signal doesn't go straight to the receiver. It bounces off walls, floor, desk, everything. The receiver gets one direct copy plus a bunch of delayed reflections stacked on top of each other. There's a clever piece called the cyclic prefix that turns this messy multipath problem into a clean per-subcarrier multiplication: (Y = H*X). Since the transmitter sends known pilot values, the receiver just divides to recover H. That H, one complex number per subcarrier per antenna, is CSI. So when we open a Widar .dat file and see the shape [packets, 30, 3], we are literally looking at numbers that came straight out of an FFT inside an Intel 5300 WiFi card. 

  (I also worked through the actual math behind this — computing IFFTs by hand for small cases to see how putting energy on one subcarrier produces a specific sinusoid in time, and running the FFT back to confirm it recovers the original symbols. Doing it on paper made it click that the transmitter and receiver aren't doing anything mysterious, just an invertible sum of sinusoid.)
  

  ## Learnings from the papers
  In SpotFi (Kotaru et al.), instead of memorising what CSI looks like at each location, they use the phase differences across antennas and subcarriers to estimate the Angle of Arrival and Time of Flight of each signal path, and then triangulate the position from that. They report around 40 cm accuracy on ordinary WiFi cards, and no special hardware is being used. The catch though is that the whole setup assumes the receiver is sitting still at a known spot and orientation. The moment we move the receiver, our reference frame moves with it, and the AoA numbers became irrelevant now.

  The Ma et al. survey (WiFi Sensing with Channel State Information) is upfront about CSI being rich but genuinely messy to work with. They walk through hardware impairments like carrier frequency offset, sampling frequency offset, and packet detection delay, all of which corrupt the phase before we get to do anything meaningful with it. They also cover coherence time, which is basically the shelf life of a CSI measurement before motion in the environment changes it. The interesting bit for me is that almost the entire survey assumes the receiver itself is not moving, the motion they worry about is people walking, gestures, doors opening. Basically a moving reciever is not covered there as well.
  
  ## Where it breaks for a moving drone
  The one thing all of these methods quietly assume is that the same spot produces the same signal each time we visit it. A drone breaks that assumption in a bunch of ways at once — it changes orientation, so the "fingerprint" of a location isn't really fixed anymore; it moves, so it injects its own Doppler on top of whatever the algorithm is trying to read; and it vibrates, which at a 5 cm wavelength is not nothing. Basically the receiver stops being a passive observer of the channel and becomes a source of noise itself. I'll get into the specifics in part 2.




## Part 2 — Building something and observations out of it
  
  ## Intorduction: 
     Dataset: Widar 3.0, day 20181128, user 6 subset (about 1 GB unzipped). I downloaded it from the authors' Tsinghua Cloud mirror since IEEE DataPrt wasn't surfacing the files for me.
     Task: 5-way position classification. Each .dat filename encodes the position ID as the third number in userN-a-b-c-d-rR.dat, and I use that as the label.
     Receiver: only receiver 1. Widar records 6 receivers per gesture, but one is enough to make the point here.
     Feature: for each file, I take the mean amplitude across all packets, per subcarrier, on antenna 0. That gives 30 numbers per recording, and that's the entire feature vector.
     Model: scikit-learn RandomForestClassifier, 100 trees, defaults everywhere else.
     Split: 80/20 stratified train/test.

  ## What the code actually does
  The widar_loader.py opens a .dat file and pulls out the CSI array using csiread; features.py takes that array and reduces it to 30 numbers, the mean amplitude on each subcarrier; classify.py is where everything comes together, it walks through every receiver-1 file, stacks the feature vectors into a matrix, reads the labels off the filenames, does the 80/20 split, fits the Random Forest, and prints accuracy and a confusion matrix.

  ## Output and conclusions:
     Files parsed: 750
     Accuracy: 66.7% on the held-out 20%
     Chance baseline: 20% (5 classes)

  Confusion matrix:
               pred=1  pred=2  pred=3  pred=4  pred=5

     true=1      24       0       3       2       1
     true=2       1      25       0       1       3
     true=3       4       0      21       4       1
     true=4       3       1       4      16       6
     true=5       1       2       2      11      14

  Feature matrix shape: (750, 30)
  Accuracy: 0.667

  Positions 1, 2, and 3 classify reasonably cleanly, somewhere in the 70–86% recall range. Positions 4 and 5 keep getting confused with each other, 6 of the true-4s get called 5, and 11 of the true-5s get called 4. My guess is that 4 and 5 are physically close together in the room, so their multipath signatures end up looking similar, and mean amplitude alone doesn't have the resolution to pull them apart. That lines up with what the Ma survey says in general, pure amplitude fingerprints work best when the locations are far apart and the multipath geometries are meaningfully different.

  I think adding phase-difference features between antenna pairs (SpotFi-style), or looking at variance across packets instead of just the mean, would probably lift 4 and 5. But I kept the assignment simple, and tried to reflect more on whatever I have learned till now. 

  ## What changes when the receiver is on a drone

  Widar 3.0 was collected with receivers bolted to tripods and a person moving around a fixed grid of positions. The whole reason fingerprinting works at all is that the receiver stays still, the room stays still, and only the thing being sensed (the person) moves.  If we put the receiver on a drone then everything changes, we no longer observer correct location detection because of the following reasons:

  1. The drone doesn't hold still; It rolls and pitches constantly for stabilisation, so the antennas keep re-orienting a few degrees several times a second. That means the angle of arrival of every path is drifting all the time. Anything SpotFi-style that assumes a fixed array is now working off a reference frame that keeps moving.
  2. The drone injects its own Doppler; At 5.825 GHz, even 1 m/s of motion produces roughly 20 Hz of Doppler shift, and because it's the receiver moving, every multipath component picks up a different Doppler depending on the angle it arrives from. Widar in particular reads gestures off Doppler, so drone-motion Doppler basically drowns out the signal it's trying to read.
  3. Coherence time collapses; With a static receiver, CSI stays roughly stable on a millisecond scale and we can average packets to denoise. At 1 m/s at 5 GHz, the channel decorrelates in about 50 ms (roughly λ/2v). So if our feature is "mean amplitude over all packets in a recording", we are averaging over what are effectively different channels stitched together.
  4. Vibration is a real fraction of the wavelength; At 5.825 GHz the wavelength is about 5 cm, and sub-millimetre motor vibration is already a meaningful chunk of that. It ends up as phase noise on every subcarrier, unrelated to anything the sensor is actually trying to measure.

  I think fingerprinting only works when we are ensuring these two things; Recordings at the same position looks similar to each other, and recordings at different positions looks clearly different. A drone breaks the first half of that. Same position, different tilt, different vibration, different self-Doppler, resulting in the "same-spot" recordings looking different. The physical distance between positions hasn't changed, but the noise inside each position is a lot, causing classifier unable to tell the location of the drone accurately.
  
  According to me, if someone actually wanted to do localization on a drone, I don't think fingerprinting is the right approach at all. Fingerprinting treats motion as a problem to get rid of, but a drone is always moving on purpose, so it makes more sense to use the motion instead of fighting it. The Doppler shift in the CSI already tells us how the drone is moving relative to its surroundings, and every drone already has an IMU measuring its own acceleration and rotation. Combining those two may give a much better sense of where the drone is than trying to match its CSI to a stored fingerprint. But that's a different assignment altogether;


