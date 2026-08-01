import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(9, 6.5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 10)
ax.axis("off")

def box(x, y, w, h, text, fc):
    b = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
                       linewidth=1.5, edgecolor="#333333", facecolor=fc)
    ax.add_patch(b)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=10, fontweight="bold", color="#1a1a1a")

def arrow(x1, y1, x2, y2):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=18,
                        linewidth=1.8, color="#333333")
    ax.add_patch(a)

ax.text(5, 9.5, "SYSTEM ARCHITECTURE", ha="center", fontsize=15, fontweight="bold")
ax.text(5, 9.0, "Temperature Measurement Using LM35", ha="center", fontsize=11)

# Power supply top
box(3.5, 7.6, 3.0, 0.9, "Power Supply\n(5V DC / USB)", "#cfe2f3")
# LM35 left
box(0.4, 5.1, 2.7, 1.1, "LM35\nTemperature Sensor\n(Analog Output)", "#fce5cd")
# Arduino center
box(3.5, 5.0, 3.0, 1.3, "Arduino Uno\n(ATmega328P)\n10-bit ADC & Processing", "#d9ead3")
# Serial monitor bottom
box(3.5, 2.6, 3.0, 1.0, "Serial Monitor\n(Arduino IDE Output)", "#d9d2e9")

# arrows
arrow(5.0, 7.6, 5.0, 6.3)          # power -> arduino
arrow(3.1, 5.65, 3.5, 5.65)        # lm35 -> arduino
arrow(5.0, 5.0, 5.0, 3.6)          # arduino -> serial

# power also feeds LM35 (side path)
arrow(3.5, 7.9, 1.75, 7.9)
ax.plot([1.75, 1.75], [7.9, 6.2], color="#333333", linewidth=1.8)
arrow(1.75, 6.25, 1.75, 6.2)

ax.text(2.2, 7.05, "5V", fontsize=8, color="#555")
ax.text(5.15, 6.9, "5V", fontsize=8, color="#555")
ax.text(3.25, 5.85, "Vout", fontsize=8, color="#555")
ax.text(5.15, 4.2, "USB Serial", fontsize=8, color="#555")

plt.tight_layout()
plt.savefig("/Users/adeshkanna/Downloads/hci_final/architecture_diagram.png", dpi=200, bbox_inches="tight")
print("saved")
