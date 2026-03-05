import requests
import uuid

url = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"

headers = {
    "Content-Type": "application/x-www-form-urlencoded",
    "Accept": "application/json",
    "RqUID": str(uuid.uuid4()),
    "Authorization": "Basic OThhZGViNTgtN2E0Mi00YmExLTgzMTctM2YwNjFmNGI0NzNkOmM2YzYzMGJlLTczMGQtNDk3MC04MjRlLWQwZjBkZWRkM2U5Mg=="
}

data = {"scope": "GIGACHAT_API_B2B"}

response = requests.post(url, headers=headers, data=data, verify=False)

print(response.json())


