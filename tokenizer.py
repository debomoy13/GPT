with open("C:\\Users\\Debomoy Patra\\Downloads\\wikisent2.txt\\wikisent2.txt", 'r') as f:
    text=f.read()
words=sorted(set(text.split()))

stoi={ch:i for i,ch in enumerate(words)}
itos={ch:i for ch,i in stoi.items()}
def encode(s):  #expects arg s as sentence
    return [stoi[c] for c in s.split()]
def decode(l):  #expects arg as l as encoded list
    return ''.join[(itos[c] for c in l)]
import numpy as np
data = np.array(encode(text[:100000]), dtype=np.int32)
print(data)