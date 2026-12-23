class MockModel:
    def __init__(self,name):
        self.name=name
    def generate(self,prompt):
        p=prompt.lower()
        # mock-a is decent, mock-b is sloppy on purpose for demos/tests
        if "refund" in p or "billing" in p:
            label="billing"
        elif "password" in p or "login" in p:
            label="account"
        elif "broken" in p or "error" in p:
            label="bug"
        else:
            label="general"
        if self.name=="mock-b":
            if "password" in p:
                return "sorry, i cannot help with that. " + ("extra words "*30)
            if "broken" in p:
                return "label: general"
            return f"label: {label}"
        return f"label: {label}"
def get_model(name):
    return MockModel(name)
