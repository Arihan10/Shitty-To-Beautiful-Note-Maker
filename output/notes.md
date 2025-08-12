[Diagram: Circuit with resistors and an ohmmeter]

**#1 measures 1 Ω, #2 measures 2 Ω, #3 measures 3 Ω**

In fact, in general, ohmmeters measure the equivalent resistance between their terminals. This can get **hard** to watch.

[Diagram: Three resistors in parallel]

**All 3 resistors are in parallel**

The ohmmeter does not measure 1 Ω. It measures $R_{eq}$, which is:

$$
\frac{1}{R_{eq}} = \frac{1}{1} + \frac{1}{1} + \frac{1}{1} \implies R_{eq} = \frac{1}{3} \, \Omega
$$

Sometimes you want this if you made an equivalent resistor to want to verify you did it right. Other times, you only want a **specific resistor**. In this case, you would need to physically remove the resistor or measure it some other way.

## **A VERY WRONG THING TO DO**

Connecting an ohmmeter to a circuit with non-resistive elements will produce nonsense.

[Diagram: Circuit with voltage source and resistors]

Now the ohmmeter's little current competes with the voltage source. It may even read negative resistance!

---

## Original Image

![Original Image](images/original_img_test.png)
