from experiments.v3w_quality import gather, SCENES
from experiments.v3w_optics import VARIANTS

if __name__ == "__main__":
    gather("smooth",VARIANTS,SCENES,"optics")
