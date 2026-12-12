from sklearn.datasets import fetch_covtype
from sklearn.model_selection import train_test_split


RANDOM_STATE = 42


def load_and_split_data():
    df = fetch_covtype(as_frame=True).frame

    X = df.drop(columns="Cover_Type")
    y = df["Cover_Type"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def main():
    X_train, X_val, X_test, y_train, y_val, y_test = (
        load_and_split_data()
    )

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples:", len(X_test))
    print("Features:", X_train.shape[1])

    for name, labels in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test),
    ]:
        percentages = (
            labels.value_counts(normalize=True)
            .sort_index() * 100
        )
        print(f"\n{name} class distribution (%):")
        print(percentages.round(2))

    assert X_train.index.intersection(X_val.index).empty
    assert X_train.index.intersection(X_test.index).empty
    assert X_val.index.intersection(X_test.index).empty

    print("\nData splitting completed successfully!")


if __name__ == "__main__":
    main()
