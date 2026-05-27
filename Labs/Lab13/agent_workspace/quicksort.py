def quicksort(arr):
    """Sorts a list of integers in ascending order using the quicksort algorithm."""
    if len(arr) <= 1:
        return arr
    
    # Choose pivot (middle element)
    pivot = arr[len(arr) // 2]
    
    # Partition the array
    left = [x for x in arr if x < pivot]
    middle = [x for x in arr if x == pivot]
    right = [x for x in arr if x > pivot]
    
    # Recursively sort and combine
    return quicksort(left) + middle + quicksort(right)


if __name__ == "__main__":
    # Example usage
    test_array = [3, 6, 8, 10, 1, 2, 1]
    sorted_array = quicksort(test_array)
    print(f"Original: {test_array}")
    print(f"Sorted: {sorted_array}")
