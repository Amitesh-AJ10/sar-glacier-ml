
SAR - stands for Synthetic Aperture Radar.

As to why we need this in the first place, in many use-cases like urban planning, checking deforestation levels, flood prediction, etc. Someone has to map the extent as to how much something is happening, like how much deforestation is happening and this before used to be done manually where people would go to the places of interest and manually track that the trees have been cut and so far. This is extremely time-consuming and high-effort, to solve this problem, we started working with satellite images/radars. Coming to the recent developments since the manual checking, right now this mapping, geospatial localization can be done with the help of either Synthetic Aperture Radar or Optical Imagery.

Optical Imagery from what I understand is the process of using light or rays that are reflected back by obstacles, things of interest. So if I had to explain this in simple -> Let’s take a smartphone camera, and you’re trying to take a photo of a flower, you will be able to take this picture only if there is light being reflected off the flower and then captured by your phone lens. Since you’ll be able to catch the various different intensity, brightness etc. Now let’s take a different case, if we are in a dark cave, and imagine you want to take a photo of a bat that you see, you will not be able to take it with your phone camera, you would need an alternative like maybe a different type of camera, something you can imaging the bat has. The bat will know that you’re since it’s using a concept called echolocation where it emits extremely high frequency waves and it’s able to track where X is based on time taken for the waves to reach the bat again after bouncing off things.

This same concept is done in Synthetic Aperture Radar. In SAR -> Microwaves are used - this also means we don’t need light. So we can use these waves and in the same way the bat tracks where the obstacles are, we can figure out where trees, water, buildings, glaciers are.

Why the word synthetic - when we need a high resolution basically the amount of detail you can catch in a certain area (pretty much like zoom - catching more amount of pixels in the same area of interest) this resolution is directly related to ratio of sensor wavelength to length of sensor antenna. For a given wavelength, the longer the antenna, the better the resolution. Taken from https://www.earthdata.nasa.gov/learn/earth-observation-data-basics/sar - From a satellite in space operating at a wavelength of about 5 cm (C-band radar), in order to get a spatial resolution of 10 m, you would need a radar antenna about 4,250 m long. (That's over 47 football fields!) - to account for this scientists came up with a technique in which a sequence of acquisitions from a shorter antenna are combined to simulate a much larger antenna, which leads to providing higher resolution data.

Few key concepts based on research
Polarization - two orientations (the way in which the waves are fired) horizontally and vertical
Horizontal -> side to side movement, vertical -> up-down movement
Basically whenever the rays are being reflected back, different objects reflect back in different ways, so based off how the reflected rays are across both these orientations on a area of interest, we can figure out the type of texture we are dealing with.


Incidence angle
The satellite emitting the microwaves is not directly above the region of interest and is at an angle, this angle is used to figure out the depth or how tall a certain thing is. Imagine we take a mountain and a person(imaging this happening in a completely dark setting) and if we shoot a flashlight at the top of mountain then we can only see a triangle at the top part of mountain, but if we change the angle and view from the slant angle, then we get a sense of height of the mountain. This is basically how the incidence angle works, since the satellite looks from only one side - we might not be able to see the other side of a building let’s say so we can estimate the tallness and width based off the incidence	 angle concept.



Speckle
When these rays are emitted they are bounced off millions of obstacles/particles/objetcs and this creates noise since the waves are coming in the way of each other, this is called speckle.


Also one other point we have to count is that when we are using a satellite it’s looking at objects at a lean, and to be able to accurately predict the location we have to apply transformation to align with the standard map. - Called Geometric Correction.

A couple of application areas that seem interesting to you (e.g., flood mapping, land‑cover mapping, urban change).
I was exploring the areas and the one I just felt like doing is Glacier and Ice Melting because it’s not a common escape and I would love to even explore change detection as a technique using ML frameworks.
I have worked on identification and segmentation a bit but change detection is what I could work on and learn the details on how we can implement solutions for this.
The other areas after Glacier and Ice Melting that seem interesting to work on are Maritime Surveillance (Oil Spills, Tracking Ship Movements) or Crop Monitoring where we can track plant growth cycles and health to predict yield.