import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
import dtreeviz  # FIXED: Modern import style
import graphviz  # Imported to handle the layout rendering

# 1. Load the Iris dataset from your local folder
iris = pd.read_csv("iris.csv")

# define data and target variables (Matched to your CSV's exact column headers)
y = iris["Species"]
x = iris[["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]]

# 2. Split the dataset into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# 3. Train a DecisionTreeClassifier using entropy (Information Gain)
model = DecisionTreeClassifier(criterion='entropy', max_depth=3, random_state=42)  
model.fit(x_train, y_train)

print("Model trained successfully!")

# 4. Visualize the decision tree using the standard scikit-learn + graphviz API
print('\n================ VISUAL GRAPHVIZ GENERATION ================')
try:
    # Export the tree structure into standard Graphviz DOT format
    dot_data = tree.export_graphviz(
        model, 
        out_file=None, 
        feature_names=list(x.columns),  
        class_names=list(y.unique()),  
        filled=True,          # Colors the boxes automatically
        rounded=True,         # Rounds the sharp box corners
        special_characters=True
    )
    
    # Render and save the tree as a PDF file
    graph = graphviz.Source(dot_data)
    graph.render("iris_entropy_tree")  # Saves a file named 'iris_entropy_tree.pdf'
    print("Success! A beautiful visual flowchart has been saved in D:\\xyz as 'iris_entropy_tree.pdf'")
    
except Exception as e:
    print("\n[Note] Beautiful visual window failed because Graphviz isn't fully configured on Windows.")
    print("Falling back to standard text tree layout instead:\n")
    print(tree.export_text(model, feature_names=list(x.columns)))
