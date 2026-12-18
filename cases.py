"""Self-contained, deterministic payment classification examples. No customer inputs."""
import json
import random

LABELS = ('A','B','C','D')
RULES = ('Decide the invoice action. A = settle a verified, exact, final payment. '
         'B = ignore a previously applied receipt. C = wait for a pending receipt. '
         'D = review invalid evidence, currency or amount. Check validity before duplicates, '
         'and duplicates before status. Return one uppercase letter only.')

def examples(split):
    tags = {'train':(41,24), 'validation':(59,8), 'test':(103,12)}
    seed, blocks = tags[split]
    rng = random.Random(seed)
    for j in range(blocks):
        for label in LABELS:
            amount = rng.randint(100, 950000)
            currency = rng.choice(['EUR','USD','SGD','GBP'])
            status = 'pending' if label=='C' else 'final'
            duplicate = label=='B'
            valid = True
            received, paid = currency, amount
            if label=='D':
                if j%3==0: valid=False
                if j%3==1: paid+=rng.choice([-1,1,500])
                if j%3==2: received='JPY'
            if split=='train':
                details = [f'Invoice {amount} {currency}',f'Receipt {paid} {received}',f'Signature valid {valid}',f'Already applied {duplicate}',f'Status {status}']
                rng.shuffle(details)
                text = '. '.join(details)+'.'
            elif split=='validation':
                text = (f'Bill for {currency} {amount}. Incoming {received} {paid} is {status}. '
                        f'Signature verified = {valid}. Previously posted = {duplicate}.')
            else:
                text = (f'Expected {amount} in {currency}. The payment is {status} and the signature is '
                        f'{"valid" if valid else "invalid"}. We {"already applied" if duplicate else "have never applied"} '
                        f'this receipt for {paid} in {received}.')
            yield {'id':f'{split}-{j:02}-{label}', 'prompt':RULES+'\nAll amounts in minor units. '+text,
                   'label':label}

if __name__=='__main__':
    for part in ('train','validation','test'):
        for row in examples(part):
            print(json.dumps(row,sort_keys=True))
