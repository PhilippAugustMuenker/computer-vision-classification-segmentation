import sys
import pickle
import matplotlib.pyplot as plt



pfad_zum_laden = "Models/Multi_Segmentation.pkl"
print("test")
if __name__ == "__main__":
    

    bildpfad = sys.argv[1]


    with open(pfad_zum_laden, "rb") as datei:
        geladene_segmentation = pickle.load(datei)


    bild = plt.imread(bildpfad)
    geladene_segmentation.Klassifikation(bild)
     