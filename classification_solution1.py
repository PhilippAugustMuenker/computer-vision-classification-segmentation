import sys
import pickle
import matplotlib.pyplot as plt



pfad_zum_laden = "Models/DCT_Classificator.pkl"

if __name__ == "__main__":
    

    bildpfad = sys.argv[1]


    with open(pfad_zum_laden, "rb") as datei:
        Classifcation = pickle.load(datei)


    bild = plt.imread(bildpfad)
    Classifcation.classification(bild)
    
