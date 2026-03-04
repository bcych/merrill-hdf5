from merrill_hdf5 import MerrillModel

if __name__ == "__main__":
    print("Enter hdf5 file path: ")
    filepath = input()
    barrier = MerrillModel(filepath)
    print("Plotting 3D Model For File: " + filepath)
    barrier.plot()
    print("Plotting Distance Matrix for Barrier")
    barrier.plot_distances()
