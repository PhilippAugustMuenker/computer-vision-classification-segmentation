import sys
import pickle
import matplotlib.pyplot as plt



pfad_zum_laden = "Models/MLP_Classificator.pkl"

if __name__ == "__main__":
    

    bildpfad = sys.argv[1]


    with open(pfad_zum_laden, "rb") as datei:
        classification = pickle.load(datei)


    bild = plt.imread(bildpfad)
    classification.classification(bild)
    
