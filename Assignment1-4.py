#Assignment1
print("Assignment1")
def spiral_print(matrix):
    if not matrix:
        return

    # Initialize boundaries
    top = 0
    bottom = len(matrix) - 1
    left = 0
    right = len(matrix[0]) - 1

    result = []

    while top <= bottom and left <= right:
        # 1. Traverse from Left to Right (Top Row)
        for i in range(left, right + 1):
            result.append(matrix[top][i])
        top += 1

        # 2. Traverse from Top to Bottom (Right Column)
        for i in range(top, bottom + 1):
            result.append(matrix[i][right])
        right -= 1

        # 3. Traverse from Right to Left (Bottom Row)
        if top <= bottom: # Check to prevent duplicate printing
            for i in range(right, left - 1, -1):
                result.append(matrix[bottom][i])
            bottom -= 1

        # 4. Traverse from Bottom to Top (Left Column)
        if left <= right: # Check to prevent duplicate printing
            for i in range(bottom, top - 1, -1):
                result.append(matrix[i][left])
            left += 1

    # Print the final result space-separated
    print(*(result))

# --- Driver Code based on your example ---
matrix_input = [
    [1,  2,  3,  4,  5],
    [6,  7,  8,  9,  10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
]

print("Spiral Output:")
spiral_print(matrix_input)

#Assigment2
print("Assignment2")
def count_word_frequency(text):
    # 1. Normalize case and split the string into a list of words
    # .lower() ensures case-insensitivity
    words = text.lower().split()
    
    # 2. Create an empty dictionary
    word_counts = {}
    
    # 3. Iterate through the list
    for word in words:
        if word in word_counts:
            word_counts[word] += 1
        else:
            word_counts[word] = 1
            
    return word_counts

# --- Driver Code ---
sample_text = "Apple banana apple orange banana apple"
result = count_word_frequency(sample_text)

print("Word Frequencies:")
for word, count in result.items():
    print(f"{word}: {count}")

#Assignment3
print("Assignment3")    
def is_palindrome_iterative(s):
    # Initialize pointers
    left = 0
    right = len(s) - 1
    
    while left < right:
        # Compare characters at the pointers
        if s[left] != s[right]:
            return False
        
        # Move pointers inward
        left += 1
        right -= 1
        
    return True

# --- Testing Iterative ---
print(f"Iterative 'radar': {is_palindrome_iterative('radar')}")
print(f"Iterative 'hello': {is_palindrome_iterative('hello')}")
print(f"Iterative 'Kaushik': {is_palindrome_iterative('Kaushik')}")

#Assignment4
print("Assignment4")
def is_prime(n):
    # 1. Handle edge cases: 
    # Numbers <= 1 are not prime.
    if n <= 1:
        return False
    
    # 2. Loop from 2 up to the square root of n
    # We use (n ** 0.5) to get the square root.
    # We add +1 to the range ensures we include the square root itself.
    limit = int(n ** 0.5) + 1
    
    for i in range(2, limit):
        if n % i == 0:
            return False # Found a divisor, so it's NOT prime
            
    return True # No divisors found, so it IS prime

# --- Driver Code ---
print(f"is_prime(2): {is_prime(2)}")   # Expected: True
print(f"is_prime(6): {is_prime(6)}")   # Expected: False
print(f"is_prime(1): {is_prime(1)}")   # Expected: False
print(f"is_prime(29): {is_prime(29)}") # Expected: True
